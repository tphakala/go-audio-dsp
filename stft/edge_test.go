package stft

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
	"time"
)

// The tests below derive the expected frame schedule and windows from the
// behaviour model in the EdgeAnalyzer doc, written out independently of edge.go:
// the padded stream is Z0 zeros, the signal, then Dz zeros, and frame k is
// P[k*S : k*S+N].

// edgeLead returns the lead zero count ceil((n-s)/2).
func edgeLead(n, s int) int { return (n - s + 1) / 2 }

// edgeDrain returns the drain zero count for a signal of l samples.
func edgeDrain(n, s, l int) int {
	r := l % s
	dz := (n - s) / 2
	if r >= s/2 {
		dz += s - r
	}
	return dz
}

// edgePadded builds the padded stream for sig.
func edgePadded(sig []float32, n, s int) []float32 {
	p := make([]float32, 0, edgeLead(n, s)+len(sig)+edgeDrain(n, s, len(sig)))
	p = append(p, make([]float32, edgeLead(n, s))...)
	p = append(p, sig...)
	return append(p, make([]float32, edgeDrain(n, s, len(sig)))...)
}

// edgeFrameCount is the number of frames the padded stream holds.
func edgeFrameCount(n, s, l int) int {
	total := edgeLead(n, s) + l + edgeDrain(n, s, l)
	if total < n {
		return 0
	}
	return (total-n)/s + 1
}

func noErr(tb testing.TB, err error) {
	tb.Helper()
	if err != nil {
		tb.Fatal(err)
	}
}

func isInvalid(tb testing.TB, err error, ctx string) {
	tb.Helper()
	if !errors.Is(err, ErrInvalidConfig) {
		tb.Errorf("%s: err = %v, want it to wrap ErrInvalidConfig", ctx, err)
	}
}

func closeRel(tb testing.TB, got, want, rel float64, ctx string) {
	tb.Helper()
	if math.Abs(got-want) > rel*math.Abs(want) {
		tb.Errorf("%s: got %.9g, want %.9g (relative tolerance %g)", ctx, got, want, rel)
	}
}

func sameInt[T ~int | ~int64 | ~uint64](tb testing.TB, got, want T, ctx string) {
	tb.Helper()
	if got != want {
		tb.Errorf("%s: got %d, want %d", ctx, got, want)
	}
}

func rampSignal(l int) []float32 {
	x := make([]float32, l)
	for i := range x {
		x[i] = float32(i + 1)
	}
	return x
}

func noiseSignal(l int, seed uint64) []float32 {
	r := rand.New(rand.NewPCG(seed, 99))
	x := make([]float32, l)
	for i := range x {
		x[i] = float32(r.Float64()*2 - 1)
	}
	return x
}

func newEdge(tb testing.TB, n int, shape WindowShape) *EdgeAnalyzer {
	tb.Helper()
	a, err := NewEdgeAnalyzer(EdgeConfig{FrameSize: n, Shape: shape})
	noErr(tb, err)
	return a
}

// newEdgeCached builds an analyzer over the window cache c.
func newEdgeCached(tb testing.TB, n int, shape WindowShape, c *edgeWindowCache) *EdgeAnalyzer {
	tb.Helper()
	a, err := newEdgeAnalyzer(EdgeConfig{FrameSize: n, Shape: shape}, c)
	noErr(tb, err)
	return a
}

// newEdgeIsolated builds an analyzer over a private cache with the default
// budget. Reference runs use it so that a wrong cache key cannot make the
// reference and the analyzer under test read the same wrong window.
func newEdgeIsolated(tb testing.TB, n int, shape WindowShape) *EdgeAnalyzer {
	tb.Helper()
	return newEdgeCached(tb, n, shape, newEdgeWindowCache(edgeWindowCacheBytes))
}

var hannShape = WindowShape{Family: ShapeHann}

func dolphShape(att float64) WindowShape {
	return WindowShape{Family: ShapeDolphChebyshev, AttenuationDB: att}
}

// runEdge feeds sig in one call, finishes, and returns every frame's power.
func runEdge(a *EdgeAnalyzer, hop int, sig []float32) ([][]float32, error) {
	if err := a.Reset(hop); err != nil {
		return nil, err
	}
	var frames [][]float32
	collect := func(power []float32) { frames = append(frames, slices.Clone(power)) }
	a.Feed(sig, collect)
	a.Finish(collect)
	return frames, nil
}

// A wrong lead count, slide or drain length shows up as a frame whose contents
// differ from the padded stream.
func TestEdgeFrameContents(t *testing.T) {
	for _, g := range []struct{ n, s int }{{16, 5}, {16, 7}, {16, 16}, {16, 1}, {256, 127}, {1024, 350}} {
		a := newEdge(t, g.n, hannShape)
		for l := 0; l <= 3*g.n; l++ {
			sig := rampSignal(l)
			p := edgePadded(sig, g.n, g.s)
			noErr(t, a.Reset(g.s))
			k := 0
			check := func([]float32) {
				lo := k * g.s
				if lo+g.n > len(p) {
					t.Fatalf("N=%d S=%d L=%d: frame %d runs past the padded stream (len %d)", g.n, g.s, l, k, len(p))
				}
				if !slices.Equal(a.buf, p[lo:lo+g.n]) {
					t.Fatalf("N=%d S=%d L=%d: frame %d holds %v, want %v", g.n, g.s, l, k, a.buf, p[lo:lo+g.n])
				}
				k++
			}
			a.Feed(sig, check)
			a.Finish(check)
			if want := edgeFrameCount(g.n, g.s, l); k != want {
				t.Fatalf("N=%d S=%d L=%d: %d frames, want %d", g.n, g.s, l, k, want)
			}
		}
	}
}

// The frame count agrees across the emitted count, NumFrames and the closed form
// floor(L/S) + (L mod S >= floor(S/2)).
func TestEdgeNumFrames(t *testing.T) {
	for _, g := range []struct{ n, s int }{{16, 5}, {16, 7}, {16, 16}, {16, 1}, {256, 127}, {1024, 350}} {
		a := newEdge(t, g.n, hannShape)
		for l := 0; l <= 3*g.n; l++ {
			frames, err := runEdge(a, g.s, make([]float32, l))
			noErr(t, err)
			closed := l / g.s
			if l%g.s >= g.s/2 {
				closed++
			}
			if len(frames) != closed || a.NumFrames(int64(l)) != int64(closed) || edgeFrameCount(g.n, g.s, l) != closed {
				t.Fatalf("N=%d S=%d L=%d: emitted %d, NumFrames %d, closed form %d, padded-stream count %d",
					g.n, g.s, l, len(frames), a.NumFrames(int64(l)), closed, edgeFrameCount(g.n, g.s, l))
			}
		}
	}
}

// Widths measured with sox 14.4.2 (Homebrew 14.4.2_6, -V4): the PNG width equals
// the frame count because one frame per column holds at these geometries.
//
//	sox clip.wav -n trim 0 <L>s spectrogram -x 1026 -y 513 -d 15 -r      (N=1024, S=350)
//	sox clip.wav -n trim 0 <L>s spectrogram -x 2050 -y 1025 -d 15 -w dolph -r   (N=2048, S=175)
//
// The short lengths include cases where sox's internal read position is
// negative, so this pins the drain length modulo L mod S.
func TestEdgeNumFramesSoxTable(t *testing.T) {
	tables := []struct {
		n, s int
		want map[int]int
	}{
		{1024, 350, map[int]int{1: 0, 100: 0, 174: 0, 175: 1, 200: 1, 336: 1, 337: 1, 338: 1, 349: 1, 350: 1, 524: 1, 525: 2, 1000: 3, 48000: 137, 72000: 206}},
		{2048, 175, map[int]int{1: 0, 100: 1, 174: 1, 175: 1, 200: 1, 336: 2, 350: 2, 524: 3, 525: 3, 1000: 6, 48000: 274, 72000: 411}},
	}
	for _, tb := range tables {
		a := newEdge(t, tb.n, hannShape)
		noErr(t, a.Reset(tb.s))
		for l, want := range tb.want {
			if got := a.NumFrames(int64(l)); got != int64(want) {
				t.Errorf("N=%d S=%d L=%d: NumFrames = %d, sox width %d", tb.n, tb.s, l, got, want)
			}
			frames, err := runEdge(a, tb.s, make([]float32, l))
			noErr(t, err)
			if len(frames) != want {
				t.Errorf("N=%d S=%d L=%d: emitted %d frames, sox width %d", tb.n, tb.s, l, len(frames), want)
			}
		}
	}
}

// Drain lengths printed by sox 14.4.2_6 (-V4, "flushed end") for (L, N, S).
func TestEdgeDrainLength(t *testing.T) {
	for _, c := range []struct{ l, n, s, want int }{
		{48000, 1024, 350, 337}, {48000, 256, 127, 70}, {48000, 512, 233, 139},
		{175, 1024, 350, 512}, {200, 1024, 350, 487}, {1000, 1024, 350, 387},
		{1000, 2048, 175, 986}, {100, 2048, 175, 1011},
	} {
		a := newEdge(t, c.n, hannShape)
		noErr(t, a.Reset(c.s))
		if got := a.drainLen(int64(c.l)); got != c.want {
			t.Errorf("L=%d N=%d S=%d: drainLen = %d, sox drained %d", c.l, c.n, c.s, got, c.want)
		}
	}
}

// symmetricShape returns the shape_m window from public pieces, in float64
// precision of the float32 generators: Hann from GenerateWindow, Dolph from
// DolphChebyshevSymmetric divided by its centre sample.
func symmetricShape(t *testing.T, s WindowShape, m int) []float64 {
	t.Helper()
	out := make([]float64, m)
	switch s.Family {
	case ShapeHann:
		for i, v := range GenerateWindow(HannSymmetric, m) {
			out[i] = float64(v)
		}
	case ShapeDolphChebyshev:
		w, err := DolphChebyshevSymmetric(m, s.AttenuationDB)
		noErr(t, err)
		c := float64(w[(m-1)/2])
		for i, v := range w {
			out[i] = float64(v) / c
		}
	}
	return out
}

// expectedEdgeWindow builds a frame's full-length window from the model: a drain
// frame (d >= 1 drain zeros) takes shape_m, m = N-d+1, at slot 0 with all m
// points summed; a flow frame with e lead zeros takes shape_m, m = N-e+1, at slot
// e with the first m-1 points summed. The factor is 2/sum * ((m-1)/N)^2.
func expectedEdgeWindow(t *testing.T, s WindowShape, n, e, d int) []float64 {
	t.Helper()
	m, points, at := n-e+1, n-e, e
	if d >= 1 {
		m, points, at = n-d+1, n-d+1, 0
	}
	shape := symmetricShape(t, s, m)
	var sum float64
	for _, v := range shape[:points] {
		sum += v
	}
	ratio := float64(m-1) / float64(n)
	amp := 2 / sum * ratio * ratio
	win := make([]float64, n)
	for i, v := range shape[:points] {
		win[at+i] = v * amp
	}
	return win
}

// windowTol is the relative tolerance between an analyzer window and one built
// from the public float32 generators. The worst deviation measured is 1.05e-7 on
// arm64 NEON, arm64 scalar, amd64 SSE2 and amd64 scalar alike (the float32
// rounding of the reference), so 5e-7 leaves a margin of about 5x.
const windowTol = 5e-7

// requireWindowsClose compares got with want element by element, relative to the
// larger of |want| and a thousandth of the window peak (so near-zero Hann tails
// are not judged on their last bits), and returns the worst deviation seen.
func requireWindowsClose(t *testing.T, got []float32, want []float64, ctx string) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: window length %d, want %d", ctx, len(got), len(want))
	}
	peak := 0.0
	for _, v := range want {
		peak = max(peak, math.Abs(v))
	}
	worst := 0.0
	for i := range want {
		dev := math.Abs(float64(got[i])-want[i]) / max(math.Abs(want[i]), 1e-3*peak)
		worst = max(worst, dev)
		if dev > windowTol {
			t.Fatalf("%s: window[%d] = %g, want %g", ctx, i, got[i], want[i])
		}
	}
	return worst
}

// The window each frame uses matches the model: placement at slot e or slot 0,
// the flow sum of m-1 points against the drain sum of m points, the factor, and
// the centre normalization. Dolph is the family that can see the sum rule: the
// Hann endpoint is 0, so adding it changes nothing.
func TestEdgeWindowRules(t *testing.T) {
	cases := []struct {
		name  string
		shape WindowShape
		n, s  int
	}{
		{"hann-n64", hannShape, 64, 21},
		{"dolph-40dB-n64", dolphShape(40), 64, 21},
		{"dolph-106.5dB-n256", dolphShape(106.5), 256, 127},
		{"dolph-26.1dB-n128-hop1", dolphShape(26.1), 128, 1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			a := newEdge(t, c.n, c.shape)
			var lead, drain, full int // frames seen of each kind
			worst := 0.0
			for _, l := range []int{0, 1, c.s - 1, c.s, 2 * c.s, c.n - c.s, c.n, c.n + 5, 3*c.n + 7} {
				z0 := edgeLead(c.n, c.s)
				noErr(t, a.Reset(c.s))
				k := 0
				check := func([]float32) {
					d := k*c.s + c.n - z0 - l
					e := max(0, z0-k*c.s)
					ctx := fmt.Sprintf("L=%d frame %d (e=%d d=%d)", l, k, e, d)
					worst = max(worst, requireWindowsClose(t, a.win, expectedEdgeWindow(t, c.shape, c.n, e, d), ctx))
					switch {
					case d >= 1:
						drain++
					case e > 0:
						lead++
					default:
						full++
					}
					k++
				}
				a.Feed(make([]float32, l), check)
				a.Finish(check)
			}
			if lead == 0 || drain == 0 || full == 0 {
				t.Errorf("fixture covers %d lead, %d drain and %d full-window frames, want all three", lead, drain, full)
			}
			t.Logf("worst window deviation %.3g (tolerance %g)", worst, windowTol)
		})
	}
}

// A clip this short has its only frames in the drain, and they still hold lead
// zeros. The model windows them with the drain rule (shape_m at slot
// 0, m = N-d+1), not the lead rule. N=1024, S=350, L=200: the frame has e = 337
// and d = 487, so m = 538.
func TestEdgeShortClipUsesDrainRule(t *testing.T) {
	const n, s, l = 1024, 350, 200
	a := newEdge(t, n, dolphShape(60))
	noErr(t, a.Reset(s))
	frames := 0
	a.Feed(rampSignal(l), func([]float32) { t.Fatal("no frame completes inside Feed") })
	a.Finish(func([]float32) {
		frames++
		if a.win[0] == 0 || a.win[537] == 0 {
			t.Errorf("drain window should span slots 0..537, got first %g last %g", a.win[0], a.win[537])
		}
		for i, v := range a.win[538:] {
			if v != 0 {
				t.Fatalf("window[%d] = %g, want 0 after the drain window", 538+i, v)
			}
		}
		requireWindowsClose(t, a.win, expectedEdgeWindow(t, dolphShape(60), n, 337, 487), "short clip")
	})
	sameInt(t, frames, 1, "frames")
}

// A full-scale cosine centred on a bin reads power 1 (0 dBFS) in a frame with no
// padding, for Hann and Dolph-Chebyshev at 86.4, 106.5 and 126.6 dB with N from 256
// to 2048 at bin N/8 (lower bins and lower attenuations leak more; see
// EdgeAnalyzer). Without the amplitude factor
// the level is several tens of dB higher. The measured worst error is 0.0002 dB
// on every kernel tier tried (it is leakage from the cosine's negative-frequency
// image, a property of the window), so the 0.01 dB bound leaves a 50x margin.
func TestEdgeLevel(t *testing.T) {
	const levelTolDB = 0.01
	worst := 0.0
	for _, shape := range []WindowShape{hannShape, dolphShape(86.4), dolphShape(106.5), dolphShape(126.6)} {
		for _, n := range []int{256, 512, 1024, 2048} {
			a := newEdge(t, n, shape)
			k0 := n / 8
			sig := make([]float32, 4*n)
			for i := range sig {
				sig[i] = float32(math.Cos(2 * math.Pi * float64(k0) * float64(i) / float64(n)))
			}
			noErr(t, a.Reset(0))
			z0 := edgeLead(n, a.HopSize())
			checked := 0
			k := 0
			a.Feed(sig, func(power []float32) {
				// Frames with e = 0 hold no lead zeros; the first drain frame comes after Feed.
				if k*a.HopSize() >= z0 {
					db := 10 * math.Log10(float64(power[k0]))
					worst = max(worst, math.Abs(db))
					if math.Abs(db) > levelTolDB {
						t.Errorf("%v N=%d frame %d: bin %d reads %.4f dB, want 0 within %g", shape, n, k, k0, db, levelTolDB)
					}
					checked++
				}
				k++
			})
			if checked == 0 {
				t.Fatalf("%v N=%d: no mid-stream frame checked", shape, n)
			}
		}
	}
	t.Logf("worst |level error| = %.3g dB", worst)
}

// FullWindowSum is the float64 sum of the first N points of the symmetric
// (N+1)-point window. Hann sums to N/2. The Dolph values are sox 14.4.2_6
// window_density (sum/N, printed with 6 significant digits by -V4); the 26.1 dB
// rows only match a centre-normalized window, where a peak-normalized one gives a
// different density.
func TestEdgeFullWindowSum(t *testing.T) {
	for _, n := range []int{64, 256, 1024} {
		a := newEdge(t, n, hannShape)
		closeRel(t, a.FullWindowSum(), float64(n)/2, 1e-9, fmt.Sprintf("Hann N=%d", n))
	}
	table := []struct {
		n    int
		att  float64
		want float64
	}{
		{256, 86.4, 0.39883}, {256, 106.5, 0.359028}, {256, 126.6, 0.329197}, {256, 26.1, 0.717166},
		{1024, 86.4, 0.398724}, {1024, 106.5, 0.358885}, {1024, 126.6, 0.329015}, {1024, 26.1, 0.717514},
	}
	worst := 0.0
	for _, c := range table {
		a := newEdge(t, c.n, dolphShape(c.att))
		got := a.FullWindowSum() / float64(c.n)
		worst = max(worst, math.Abs(got-c.want)/c.want)
		closeRel(t, got, c.want, 5e-6, fmt.Sprintf("Dolph N=%d A=%g density", c.n, c.att))
	}
	t.Logf("worst density deviation from sox %.3g (sox prints 6 significant digits)", worst)
}

// Reset(0) picks round(FullWindowSum) clamped to [1, N].
func TestEdgeDefaultHop(t *testing.T) {
	a := newEdge(t, 256, hannShape)
	sameInt(t, a.HopSize(), 128, "default hop of a fresh Hann N=256")
	b := newEdge(t, 1024, dolphShape(106.5))
	want := int(math.Floor(b.FullWindowSum() + 0.5))
	sameInt(t, b.HopSize(), want, "default hop of a fresh Dolph N=1024")
	noErr(t, b.Reset(60))
	noErr(t, b.Reset(0))
	sameInt(t, b.HopSize(), want, "hop after Reset(0)")
	// Sums of 336.91 and 91.91 round up; truncating them would give 336 and 91.
	sameInt(t, newEdge(t, 1024, dolphShape(126.6)).HopSize(), 337, "default hop at N=1024, 126.6 dB")
	sameInt(t, newEdge(t, 256, dolphShape(106.5)).HopSize(), 92, "default hop at N=256, 106.5 dB")
	// The N=2 Hann window is [0, 1], so the rounded sum is 1.
	sameInt(t, newEdge(t, 2, hannShape).HopSize(), 1, "default hop at N=2")
}

// Frame powers do not depend on how the input is chunked.
func TestEdgeChunkInvariance(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for _, shape := range []WindowShape{hannShape, dolphShape(86.4)} {
		for _, g := range []struct{ n, s, l int }{{64, 21, 700}, {256, 127, 1500}, {64, 1, 300}, {128, 128, 400}} {
			a := newEdge(t, g.n, shape)
			sig := noiseSignal(g.l, 11)
			want, err := runEdge(a, g.s, sig)
			noErr(t, err)
			for trial := range 8 {
				noErr(t, a.Reset(g.s))
				var got [][]float32
				collect := func(power []float32) { got = append(got, slices.Clone(power)) }
				for rest := sig; len(rest) > 0; {
					c := 1 + r.IntN(2*g.n)
					if trial == 0 {
						c = 1
					}
					c = min(c, len(rest))
					a.Feed(rest[:c], collect)
					rest = rest[c:]
				}
				a.Finish(collect)
				requireFramesEqual(t, want, got, fmt.Sprintf("%v N=%d S=%d trial %d", shape, g.n, g.s, trial))
			}
		}
	}
}

func requireFramesEqual(t *testing.T, want, got [][]float32, ctx string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d frames, want %d", ctx, len(got), len(want))
	}
	for k := range want {
		for i := range want[k] {
			if math.Float32bits(want[k][i]) != math.Float32bits(got[k][i]) {
				t.Fatalf("%s: frame %d bin %d = %g, want %g", ctx, k, i, got[k][i], want[k][i])
			}
		}
	}
}

// edgeTestKey names an edge window by its length and kind, the part of the
// cache key that varies within one (FrameSize, shape) configuration.
type edgeTestKey struct {
	m     int
	drain bool
}

// edgeWindowKeys returns the windows an analyzer needs for a clip of l samples at
// hop s, from the frame model alone: one lead window per start-edge frame, up to
// the per-kind cap and whatever the clip length, and one drain window per drain
// frame (a frame with d >= 1 drain zeros), up to the cap. The full window is not
// included.
func edgeWindowKeys(n, s, l int) map[edgeTestKey]bool {
	keys := map[edgeTestKey]bool{}
	z0 := edgeLead(n, s)
	for k := range min((z0+s-1)/s, edgeCacheWindows) {
		keys[edgeTestKey{m: n - (z0 - k*s) + 1}] = true
	}
	drainFrames := 0
	for k := range edgeFrameCount(n, s, l) {
		if d := k*s + n - z0 - l; d >= 1 && drainFrames < edgeCacheWindows {
			keys[edgeTestKey{m: n - d + 1, drain: true}] = true
			drainFrames++
		}
	}
	return keys
}

// An analyzer builds exactly the windows its geometry needs that its cache does
// not hold yet. N=2048, Dolph 106.5, hop 175, a 48000-sample clip. The drain
// windows depend on the clip length modulo the hop, the lead windows only on the
// hop, and a window of a given length is shared across hops. The expected counts
// come from edgeWindowKeys, not from the analyzer.
func TestEdgeWindowCacheReuse(t *testing.T) {
	const n, hop = 2048, 175
	shape := dolphShape(106.5)
	cache := newEdgeWindowCache(edgeWindowCacheBytes)
	a := newEdgeCached(t, n, shape, cache)
	sig := noiseSignal(48001, 3)
	// The constructor builds the full window and, through Reset(0), the lead
	// windows of the default hop.
	seen := map[edgeTestKey]bool{}
	for k := range edgeWindowKeys(n, a.HopSize(), 0) {
		if !k.drain {
			seen[k] = true
		}
	}
	sameInt(t, a.windowBuilds, uint64(1+len(seen)), "the constructor builds the full window and the default hop's lead windows into an empty cache")

	// run feeds sig[:l] at hop h and returns its frames. It asserts the builds
	// against the keys not seen before in this cache, and that the run stayed
	// under the per-kind cap (so no build went to the working buffer).
	run := func(h, l int, ctx string) [][]float32 {
		t.Helper()
		keys := edgeWindowKeys(n, h, l)
		fresh := uint64(0)
		for k := range keys {
			if !seen[k] {
				fresh++
			}
			seen[k] = true
		}
		before := a.windowBuilds
		frames, err := runEdge(a, h, sig[:l])
		noErr(t, err)
		sameInt(t, a.windowBuilds-before, fresh, ctx+": builds")
		return frames
	}

	first := run(hop, 48000, "first run")
	if len(seen) == 0 {
		t.Fatal("the key model found no edge window")
	}
	second := run(hop, 48000, "same hop and length")
	requireFramesEqual(t, first, second, "repeat run")
	run(hop, 48001, "a new length modulo the hop")

	hop175 := edgeWindowKeys(n, hop, 48000)
	shared := 0
	for k := range edgeWindowKeys(n, 174, 48000) {
		if hop175[k] {
			shared++
		}
	}
	if shared == 0 {
		t.Fatal("hops 175 and 174 share no window key; the fixture no longer tests sharing across hops")
	}
	got := run(174, 48000, "a new hop")
	want, err := runEdge(newEdgeIsolated(t, n, shape), 174, sig[:48000])
	noErr(t, err)
	requireFramesEqual(t, want, got, "hop 174 after hop 175 equals an isolated analyzer")
}

// The drain windows depend on the drain zeros fed when the first drain frame
// fires, which for a clip shorter than a frame is not a function of the clip
// length modulo the hop. N=1024, S=350: L=200 and L=550 share L mod S = 200 but
// fire their first drain frame after 487 and 137 zeros. L=200 and L=190 both emit
// one drain frame, after 487 and 497 zeros, so a key of the frame count alone would
// reuse the wrong window.
func TestEdgeDrainKeyShortClips(t *testing.T) {
	a := newEdge(t, 1024, dolphShape(100))
	shared := newEdgeWindowCache(edgeWindowCacheBytes)
	sig := noiseSignal(550, 8)
	for _, l := range []int{200, 190, 550, 200, 550} {
		got, err := runEdge(a, 350, sig[:l])
		noErr(t, err)
		want, err := runEdge(newEdgeIsolated(t, 1024, dolphShape(100)), 350, sig[:l])
		noErr(t, err)
		requireFramesEqual(t, want, got, fmt.Sprintf("L=%d on a reused analyzer", l))
		// A new analyzer on a cache that already holds the other lengths' windows.
		got, err = runEdge(newEdgeCached(t, 1024, dolphShape(100), shared), 350, sig[:l])
		noErr(t, err)
		requireFramesEqual(t, want, got, fmt.Sprintf("L=%d on a fresh analyzer over a shared cache", l))
	}
}

// Two geometries can share the first drain length and the drain frame count while
// differing in hop, and then in every later drain frame's zero count. N=64, L=4:
// hop 2 and hop 3 both fire their first drain frame after 29 zeros and emit two.
func TestEdgeDrainKeyHop(t *testing.T) {
	a := newEdge(t, 64, dolphShape(60))
	shared := newEdgeWindowCache(edgeWindowCacheBytes)
	sig := noiseSignal(4, 12)
	for _, hop := range []int{2, 3, 2, 3} {
		got, err := runEdge(a, hop, sig)
		noErr(t, err)
		want, err := runEdge(newEdgeIsolated(t, 64, dolphShape(60)), hop, sig)
		noErr(t, err)
		requireFramesEqual(t, want, got, fmt.Sprintf("hop %d on a reused analyzer", hop))
		sameInt(t, len(got), 2, "drain frames")
		got, err = runEdge(newEdgeCached(t, 64, dolphShape(60), shared), hop, sig)
		noErr(t, err)
		requireFramesEqual(t, want, got, fmt.Sprintf("hop %d on a fresh analyzer over a shared cache", hop))
	}
}

// A window whose summed points are all zero must come out zero, not NaN. At N=2
// and hop 1 the lead frame has one lead zero, so its window is the 2-point Hann
// shape [0, 0] summed over its first point: a zero sum.
func TestEdgeZeroSumWindow(t *testing.T) {
	a := newEdge(t, 2, hannShape)
	frames, err := runEdge(a, 1, []float32{1, 1, 1, 1})
	noErr(t, err)
	if len(frames) == 0 {
		t.Fatal("no frames")
	}
	for k, f := range frames {
		for i, v := range f {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("frame %d bin %d = %g, want finite", k, i, v)
			}
		}
	}
	for i, v := range frames[0] {
		if v != 0 {
			t.Errorf("lead frame bin %d = %g, want 0 (the window is all zero)", i, v)
		}
	}
}

// One reused analyzer, walked through random (hop, length) steps, produces the
// same bits as an isolated analyzer for each step. Small hops exceed the cache
// cap, so the per-frame rebuild buffer is exercised too.
func TestEdgeCacheTransitions(t *testing.T) {
	const n, steps = 512, 40
	for _, shape := range []WindowShape{hannShape, dolphShape(106.5)} {
		r := rand.New(rand.NewPCG(21, 22))
		hops := []int{1, 3, 60, 174, 175, 350, n}
		sig := noiseSignal(3*n, 4)
		reused := newEdge(t, n, shape)
		for step := range steps {
			hop, l := hops[r.IntN(len(hops))], r.IntN(3*n+1)
			got, err := runEdge(reused, hop, sig[:l])
			noErr(t, err)
			want, err := runEdge(newEdgeIsolated(t, n, shape), hop, sig[:l])
			noErr(t, err)
			requireFramesEqual(t, want, got, fmt.Sprintf("%v step %d hop %d L %d", shape, step, hop, l))
		}
	}
}

// A new analyzer per step, all over one cache, walked through random (frame
// size, shape, hop, length) steps, produces the bits of an isolated analyzer.
// The steps add windows, repeat them, reorder them and, under a budget of three
// windows, evict most of them between steps; none of it may change an output.
func TestEdgeCacheSharedTransitions(t *testing.T) {
	shapes := []WindowShape{hannShape, dolphShape(106.5), dolphShape(60)}
	sizes := []int{256, 512}
	hops := []int{1, 3, 60, 127, 174, 175, 256}
	for _, budget := range []struct {
		name  string
		bytes int
	}{{"large", edgeWindowCacheBytes}, {"three-windows", 3 * 4 * 512}} {
		t.Run(budget.name, func(t *testing.T) {
			r := rand.New(rand.NewPCG(41, 42))
			sig := noiseSignal(3*512, 5)
			cache := newEdgeWindowCache(budget.bytes)
			for step := range 60 {
				n, shape := sizes[r.IntN(len(sizes))], shapes[r.IntN(len(shapes))]
				hop, l := hops[r.IntN(len(hops))], r.IntN(3*n+1)
				got, err := runEdge(newEdgeCached(t, n, shape, cache), hop, sig[:l])
				noErr(t, err)
				want, err := runEdge(newEdgeIsolated(t, n, shape), hop, sig[:l])
				noErr(t, err)
				requireFramesEqual(t, want, got, fmt.Sprintf("step %d n %d %v hop %d L %d", step, n, shape, hop, l))
				checkEdgeCache(t, cache)
			}
		})
	}
}

// checkEdgeCache asserts the cache's bookkeeping: the byte count is the sum of its
// entries, the list and the map hold the same entries, and the budget holds.
func checkEdgeCache(tb testing.TB, c *edgeWindowCache) {
	tb.Helper()
	c.mu.Lock()
	defer c.mu.Unlock()
	sum := 0
	for k, e := range c.byKey {
		sum += 4 * k.n
		if e.elem == nil || e.elem.Value != e {
			tb.Errorf("entry %v: list element does not point back at it", k)
		}
	}
	sameInt(tb, c.bytes, sum, "cache bytes against the sum of its entries")
	sameInt(tb, c.lru.Len(), len(c.byKey), "list length against map size")
	if c.bytes > c.maxBytes && len(c.byKey) > 1 {
		tb.Errorf("cache holds %d bytes in %d entries, budget %d", c.bytes, len(c.byKey), c.maxBytes)
	}
}

// publishEdgeTest fills and publishes an entry acquired with build set, as a
// builder does.
func publishEdgeTest(e *edgeWindow, fill float32) {
	w := make([]float32, e.key.n)
	for i := range w {
		w[i] = fill
	}
	e.w, e.ok, e.done = w, true, true
	e.building.Unlock()
}

func testEdgeKey(n, m int) edgeKey { return edgeKey{n: n, shape: hannShape, m: m} }

// The cache never holds more than its budget of window data, evicts the least
// recently used entry (a hit counts as a use), and an evicted entry stays valid
// for whoever holds it. In-flight entries count toward the budget.
func TestEdgeWindowCacheBound(t *testing.T) {
	const n = 64
	c := newEdgeWindowCache(3 * 4 * n)
	k := func(m int) edgeKey { return testEdgeKey(n, m) }

	var held *edgeWindow
	for m := 1; m <= 4; m++ {
		e, build := c.acquire(k(m))
		if !build {
			t.Fatalf("key %d: first acquire is a hit", m)
		}
		publishEdgeTest(e, float32(m))
		if m == 1 {
			held = e
		}
		checkEdgeCache(t, c)
		if len(c.byKey) > 3 {
			t.Fatalf("after key %d the cache holds %d entries, budget is 3", m, len(c.byKey))
		}
	}
	if _, ok := c.byKey[k(1)]; ok {
		t.Error("key 1, the least recently used, is still cached after key 4")
	}
	if held.w[0] != 1 || held.w[n-1] != 1 {
		t.Error("an evicted entry's window changed under its holder")
	}

	// Touch key 2 so key 3 is the least recently used: a FIFO would evict key 2.
	if _, build := c.acquire(k(2)); build {
		t.Fatal("key 2 should still be cached")
	}
	e5, build := c.acquire(k(5))
	if !build {
		t.Fatal("key 5: first acquire is a hit")
	}
	publishEdgeTest(e5, 5)
	if _, ok := c.byKey[k(3)]; ok {
		t.Error("key 3 survived although it was the least recently used")
	}
	if _, ok := c.byKey[k(2)]; !ok {
		t.Error("key 2 was evicted although it was just used")
	}
	checkEdgeCache(t, c)

	// An evicted key is built again.
	if _, build := c.acquire(k(1)); !build {
		t.Error("re-acquiring an evicted key should ask for a build")
	}
	checkEdgeCache(t, c)
}

// An entry being built counts toward the budget and can be evicted, and then
// completes for its holder. Abandoning an evicted entry leaves a newer entry for
// the same key alone.
func TestEdgeWindowCacheInFlight(t *testing.T) {
	const n = 64
	c := newEdgeWindowCache(2 * 4 * n)
	k := func(m int) edgeKey { return testEdgeKey(n, m) }

	inflight, build := c.acquire(k(1))
	if !build {
		t.Fatal("first acquire is a hit")
	}
	for m := 2; m <= 3; m++ {
		e, build := c.acquire(k(m))
		if !build {
			t.Fatalf("key %d: first acquire is a hit", m)
		}
		publishEdgeTest(e, float32(m))
		checkEdgeCache(t, c)
	}
	if _, ok := c.byKey[k(1)]; ok {
		t.Fatal("the in-flight entry, the least recently used, was not evicted")
	}
	publishEdgeTest(inflight, 1)
	if !inflight.done || inflight.w[0] != 1 {
		t.Error("an evicted in-flight entry did not complete for its holder")
	}

	// A second entry for the same key, then an abandon of a stale one.
	stale, _ := c.acquire(k(4)) // evicts key 2
	c.acquire(k(5))             // evicts key 3
	c.acquire(k(6))             // evicts stale (key 4)
	if _, ok := c.byKey[k(4)]; ok {
		t.Fatal("key 4 should have been evicted")
	}
	fresh, build := c.acquire(k(4))
	if !build || fresh == stale {
		t.Fatal("re-acquiring an evicted in-flight key should give a new entry")
	}
	c.abandon(stale)
	if c.byKey[k(4)] != fresh {
		t.Error("abandoning a stale entry removed the newer entry for the same key")
	}
	checkEdgeCache(t, c)
}

// hangGuardMax caps a hang guard. One missed wake-up then costs a minute instead
// of most of the package's -timeout, and a test binary run without
// -test.timeout (built with go test -c and run on the target) still fails instead
// of hanging. A correct build wakes these waiters in well under a millisecond.
const hangGuardMax = time.Minute

// hangGuard returns a channel that fires after nine tenths of the time left until
// t's deadline (go test -timeout) when it is called, capped at hangGuardMax, or
// after hangGuardMax when the run has no deadline. A wait that selects on it
// turns a missed wake-up into a failure with a message before the test binary's
// timeout panic. Arm it outside any synctest bubble, where timers are real.
func hangGuard(t *testing.T) <-chan time.Time {
	t.Helper()
	wait := hangGuardMax
	if deadline, ok := t.Deadline(); ok {
		wait = min(wait, time.Until(deadline)*9/10)
	}
	return time.After(wait)
}

// A goroutine waiting on an entry whose builder gives up wakes, sees the entry
// is not done, and gets to build it itself. The guard turns a missing wake-up
// into a failure instead of a hang.
func TestEdgeWindowCacheAbandon(t *testing.T) {
	c := newEdgeWindowCache(edgeWindowCacheBytes)
	k := testEdgeKey(64, 7)
	owner, build := c.acquire(k)
	if !build {
		t.Fatal("first acquire is a hit")
	}
	acquired := make(chan struct{})
	result := make(chan bool, 1)
	go func() {
		e, build := c.acquire(k)
		if build || e != owner {
			result <- false
			close(acquired)
			return
		}
		close(acquired)
		done := e.wait()
		_, rebuild := c.acquire(k)
		result <- !done && rebuild
	}()
	<-acquired
	c.abandon(owner)
	select {
	case ok := <-result:
		if !ok {
			t.Error("the waiter did not see an abandoned entry and take over the build")
		}
	case <-hangGuard(t):
		t.Fatal("the waiter was not woken by abandon")
	}
	checkEdgeCache(t, c)
}

// A build that panics abandons its entry: nothing stays in the cache for the key,
// and the next caller builds it.
func TestEdgeWindowBuildPanicAbandons(t *testing.T) {
	cache := newEdgeWindowCache(edgeWindowCacheBytes)
	a := newEdgeCached(t, 64, dolphShape(60), cache)
	good := a.shape64
	a.shape64 = nil // evalShape slices it, so the next build panics
	func() {
		defer func() {
			if recover() == nil {
				t.Error("building with no shape scratch did not panic")
			}
		}()
		a.window(40, false)
	}()
	a.shape64 = good
	checkEdgeCache(t, cache)
	if _, ok := cache.byKey[edgeKey{n: 64, shape: a.shape, m: 40}]; ok {
		t.Fatal("the panicked build left its entry in the cache")
	}
	if e := a.window(40, false); !e.done || !e.ok {
		t.Error("the window was not built after the panicked attempt")
	}
}

// Many goroutines, each with fresh analyzers over one cache, get the bits of a
// serial run with isolated analyzers. Under -race this pins that the shared
// cache and the published windows have no data race. Run with a budget that
// holds everything and with one that evicts during the builds.
func TestEdgeAnalyzerConcurrent(t *testing.T) {
	type cfg struct {
		n     int
		shape WindowShape
		hop   int
	}
	cfgs := []cfg{
		{256, hannShape, 60},
		{256, dolphShape(106.5), 60},
		{256, dolphShape(106.5), 61},
		{512, dolphShape(86.4), 100},
	}
	sig := noiseSignal(3*512, 6)
	want := make([][][]float32, len(cfgs))
	for i, c := range cfgs {
		frames, err := runEdge(newEdgeIsolated(t, c.n, c.shape), c.hop, sig[:3*c.n])
		noErr(t, err)
		want[i] = frames
	}
	for _, budget := range []struct {
		name  string
		bytes int
	}{{"large", edgeWindowCacheBytes}, {"three-windows", 3 * 4 * 512}} {
		t.Run(budget.name, func(t *testing.T) {
			cache := newEdgeWindowCache(budget.bytes)
			var wg sync.WaitGroup
			for g := range 4 {
				wg.Go(func() {
					for range 3 {
						for j := range cfgs {
							i := (j + g) % len(cfgs)
							c := cfgs[i]
							a, err := newEdgeAnalyzer(EdgeConfig{FrameSize: c.n, Shape: c.shape}, cache)
							if err != nil {
								t.Errorf("goroutine %d config %d: %v", g, i, err)
								return
							}
							got, err := runEdge(a, c.hop, sig[:3*c.n])
							if err != nil {
								t.Errorf("goroutine %d config %d: %v", g, i, err)
								return
							}
							if !framesBitEqual(want[i], got) {
								t.Errorf("goroutine %d config %d: frames differ from the serial run", g, i)
							}
						}
					}
				})
			}
			wg.Wait()
			checkEdgeCache(t, cache)
		})
	}
}

// framesBitEqual reports whether two runs produced the same bits, for callers
// that cannot use the fatal requireFramesEqual.
func framesBitEqual(want, got [][]float32) bool {
	if len(want) != len(got) {
		return false
	}
	for k := range want {
		if len(want[k]) != len(got[k]) {
			return false
		}
		for i := range want[k] {
			if math.Float32bits(want[k][i]) != math.Float32bits(got[k][i]) {
				return false
			}
		}
	}
	return true
}

func TestEdgeAnalyzerConfig(t *testing.T) {
	bad := []struct {
		name string
		cfg  EdgeConfig
	}{
		{"frame size 0", EdgeConfig{FrameSize: 0}},
		{"frame size 3", EdgeConfig{FrameSize: 3}},
		{"frame size 1", EdgeConfig{FrameSize: 1}},
		{"dolph frame size 65536", EdgeConfig{FrameSize: 65536, Shape: dolphShape(100)}},
		{"hann with attenuation", EdgeConfig{FrameSize: 256, Shape: WindowShape{Family: ShapeHann, AttenuationDB: 5}}},
		{"hann with NaN attenuation", EdgeConfig{FrameSize: 256, Shape: WindowShape{Family: ShapeHann, AttenuationDB: math.NaN()}}},
		{"dolph NaN", EdgeConfig{FrameSize: 256, Shape: dolphShape(math.NaN())}},
		{"dolph 19", EdgeConfig{FrameSize: 256, Shape: dolphShape(19)}},
		{"dolph 201", EdgeConfig{FrameSize: 256, Shape: dolphShape(201)}},
		{"dolph unset attenuation", EdgeConfig{FrameSize: 256, Shape: WindowShape{Family: ShapeDolphChebyshev}}},
		{"unknown family", EdgeConfig{FrameSize: 256, Shape: WindowShape{Family: ShapeFamily(7)}}},
	}
	for _, c := range bad {
		a, err := NewEdgeAnalyzer(c.cfg)
		isInvalid(t, err, c.name)
		if a != nil {
			t.Errorf("%s: got an analyzer with the error", c.name)
		}
	}

	// A rejected Reset leaves the stream exactly as it was.
	a := newEdge(t, 256, dolphShape(86.4))
	sig := noiseSignal(1000, 2)
	noErr(t, a.Reset(100))
	var got [][]float32
	collect := func(p []float32) { got = append(got, slices.Clone(p)) }
	a.Feed(sig[:300], collect)
	for _, h := range []int{-1, 257} {
		isInvalid(t, a.Reset(h), fmt.Sprintf("Reset(%d)", h))
		sameInt(t, a.HopSize(), 100, fmt.Sprintf("hop after Reset(%d)", h))
	}
	a.Feed(sig[300:], collect)
	a.Finish(collect)
	want, err := runEdge(newEdge(t, 256, dolphShape(86.4)), 100, sig)
	noErr(t, err)
	requireFramesEqual(t, want, got, "stream interrupted by rejected Resets")

	for f, want := range map[ShapeFamily]string{ShapeHann: "hann", ShapeDolphChebyshev: "dolph-chebyshev", ShapeFamily(9): "ShapeFamily(9)"} {
		if got := f.String(); got != want {
			t.Errorf("ShapeFamily(%d).String() = %q, want %q", int(f), got, want)
		}
	}
}

func TestEdgeFinishIdempotent(t *testing.T) {
	a := newEdge(t, 128, hannShape)
	sig := noiseSignal(500, 1)
	want, err := runEdge(a, 40, sig)
	noErr(t, err)
	if len(want) == 0 {
		t.Fatal("fixture emits no frames")
	}

	count := 0
	fail := func([]float32) { count++ }
	a.Finish(fail)
	a.Feed(sig, fail)
	a.Finish(fail)
	sameInt(t, count, 0, "frames emitted by Feed and Finish after Finish")

	got, err := runEdge(a, 40, sig)
	noErr(t, err)
	requireFramesEqual(t, want, got, "Reset restores the stream")
}

// Accessors report the construction and Reset state.
func TestEdgeAccessors(t *testing.T) {
	a := newEdge(t, 512, hannShape)
	sameInt(t, a.FrameSize(), 512, "FrameSize")
	sameInt(t, a.NumBins(), 257, "NumBins")
	noErr(t, a.Reset(100))
	sameInt(t, a.HopSize(), 100, "HopSize")
	sameInt(t, a.NumFrames(-5), 0, "NumFrames of a negative length")
}

// dolphCentreInto agrees with dolph64 up to the choice of normalizer: both are
// the same unnormalized window, divided by the peak or by the centre.
func TestDolphCentreIntoMatchesDolph64(t *testing.T) {
	for _, m := range []int{1, 2, 3, 8, 255, 256, 257, 1025} {
		for _, att := range []float64{20, 26.1, 86.4, 126.6, 200} {
			peakNorm, err := dolph64(m, att)
			noErr(t, err)
			w := make([]float64, m)
			s, err := newDolphScratch(m)
			noErr(t, err)
			noErr(t, dolphCentreInto(w, s, att))
			if w[(m-1)/2] != 1 {
				t.Fatalf("m=%d A=%g: centre sample = %g, want exactly 1", m, att, w[(m-1)/2])
			}
			ratio := w[0] / peakNorm[0]
			for i := range w {
				if math.Abs(w[i]-ratio*peakNorm[i]) > 1e-12*math.Abs(w[i]) {
					t.Fatalf("m=%d A=%g: w[%d] = %g, peak-normalized %g * %g", m, att, i, w[i], peakNorm[i], ratio)
				}
			}
		}
	}
}

// naivePower returns |DFT|^2 of x*w for bins 0..n/2, in float64.
func naivePower(x, w []float32) []float64 {
	n := len(x)
	out := make([]float64, n/2+1)
	for k := range out {
		var re, im float64
		for i := range x {
			v := float64(x[i]) * float64(w[i])
			ang := -2 * math.Pi * float64((k*i)%n) / float64(n)
			re += v * math.Cos(ang)
			im += v * math.Sin(ang)
		}
		out[k] = re*re + im*im
	}
	return out
}

// dftTol bounds the difference between an analyzer frame power and a float64 DFT
// of the same windowed frame, relative to the frame's strongest bin. Measured
// worst: 3.5e-7 arm64 NEON, 3.6e-7 arm64 scalar, 4.1e-7 amd64 SSE2 and scalar, so
// 5e-6 leaves a margin of about 12x for the float32 transform on any kernel tier.
const dftTol = 5e-6

// Every frame's power agrees with a direct float64 DFT of the frame times the
// window the analyzer used, so the transform, the window placement and the power
// step are checked end to end, on whichever simd kernel tier runs.
func TestEdgePowerMatchesDFT(t *testing.T) {
	worst := 0.0
	for _, shape := range []WindowShape{hannShape, dolphShape(106.5)} {
		for _, g := range []struct{ n, s, l int }{{64, 21, 300}, {256, 127, 700}, {128, 1, 60}} {
			a := newEdge(t, g.n, shape)
			noErr(t, a.Reset(g.s))
			k := 0
			check := func(power []float32) {
				want := naivePower(a.buf, a.win)
				peak := 0.0
				for _, v := range want {
					peak = max(peak, v)
				}
				for i, v := range power {
					dev := math.Abs(float64(v)-want[i]) / max(peak, 1e-30)
					worst = max(worst, dev)
					if dev > dftTol {
						t.Fatalf("%v N=%d S=%d frame %d bin %d: power %g, DFT %g (peak %g)", shape, g.n, g.s, k, i, v, want[i], peak)
					}
				}
				k++
			}
			sig := noiseSignal(g.l, 17)
			a.Feed(sig, check)
			a.Finish(check)
		}
	}
	t.Logf("worst |power - DFT| / frame peak = %.3g (tolerance %g)", worst, dftTol)
}

// The precision guards turn a non-finite evaluation into an error instead of a
// window. A NaN attenuation drives every sample to NaN; the public constructors
// reject it earlier, so this reaches the guards directly.
func TestDolphGuardsRejectNonFinite(t *testing.T) {
	_, err := dolph64(9, math.NaN())
	isInvalid(t, err, "dolph64 with NaN attenuation")
	w := make([]float64, 9)
	s, err := newDolphScratch(9)
	noErr(t, err)
	isInvalid(t, dolphCentreInto(w, s, math.NaN()), "dolphCentreInto with NaN attenuation")
}

// Scratch that cannot be built, or a plan shorter than the window, is reported as
// an invalid configuration instead of yielding an untransformed window.
func TestDolphScratchRejectsBadSizes(t *testing.T) {
	_, err := newDolphScratch(0)
	isInvalid(t, err, "newDolphScratch(0)")
	s, err := newDolphScratch(8)
	noErr(t, err)
	big, err := newDolphScratch(9)
	noErr(t, err)
	s.re, s.im = big.re, big.im // buffers of 9 against a plan of capacity 8
	isInvalid(t, dolphInto(make([]float64, 9), s, 106.5), "dolphInto with a plan shorter than the window")
}

// A shape that cannot be evaluated yields an all-zero window and ok = false
// rather than stale or non-finite samples. buildWindow requires a zeroed dst, so
// the stale-sample half goes through buildFlow, which clears the reused working
// buffer first.
func TestEdgeUnevaluableShapeGivesZeroWindow(t *testing.T) {
	a := newEdge(t, 16, hannShape)
	a.shape.Family = ShapeFamily(9) // bypasses validate, which the constructor applies
	if _, ok := a.buildWindow(make([]float32, 16), 9, 8, 0); ok {
		t.Error("buildWindow reported ok for an unknown family")
	}
	dst := make([]float32, 16)
	for i := range dst {
		dst[i] = 1
	}
	a.buildFlow(dst, 8) // m = 9
	for i, v := range dst {
		if v != 0 {
			t.Fatalf("window[%d] = %g, want 0", i, v)
		}
	}
}

// A second analyzer with a configuration the first has already run builds no
// window: edge windows come from the process-wide cache, so only the first
// analyzer to need a window in the process pays for it. The
// configuration is used by no other test, and the assertion does not count the
// first analyzer's builds because a rerun in one process (go test -count=2)
// starts with a warm cache.
func TestEdgeAnalyzerSharesWindowsAcrossInstances(t *testing.T) {
	const n, hop = 1024, 300
	shape := dolphShape(97.3)
	sig := noiseSignal(3*n+17, 31)

	a := newEdge(t, n, shape)
	first, err := runEdge(a, hop, sig)
	noErr(t, err)

	b := newEdge(t, n, shape)
	got, err := runEdge(b, hop, sig)
	noErr(t, err)
	sameInt(t, b.windowBuilds, 0, "second analyzer builds (constructor and run)")
	requireFramesEqual(t, first, got, "second analyzer equals the first")
	want, err := runEdge(newEdgeIsolated(t, n, shape), hop, sig)
	noErr(t, err)
	requireFramesEqual(t, want, got, "second analyzer equals an isolated analyzer")
}

// The Dolph-Chebyshev plan is not built eagerly: an analyzer whose windows all
// come from the cache, at a hop that cannot reach past the cap, has none, and a
// Hann analyzer never builds one. Each analyzer uses a private cache so the
// shared one cannot make the cold row warm. That Reset builds the plan ahead of
// a past-cap frame is pinned by TestEdgeAnalyzerPastCapFeedAndFinishDoNotAllocateWhenCached.
func TestEdgeDolphPlanIsLazy(t *testing.T) {
	const n = 128
	cache := newEdgeWindowCache(edgeWindowCacheBytes)
	cfg := EdgeConfig{FrameSize: n, Shape: WindowShape{Family: ShapeDolphChebyshev, AttenuationDB: 106.5}}

	cold, err := newEdgeAnalyzer(cfg, cache)
	noErr(t, err)
	if cold.dolph == nil {
		t.Fatal("cold analyzer evaluated windows at construction but has no plan")
	}

	// The default hop's windows are now cached, so neither construction nor
	// Reset(0) evaluates anything.
	warm, err := newEdgeAnalyzer(cfg, cache)
	noErr(t, err)
	if warm.HopSize() < n/64 {
		t.Fatalf("default hop %d is below FrameSize/64; the row needs a hop that cannot reach past the cap", warm.HopSize())
	}
	if warm.dolph != nil {
		t.Fatal("warm analyzer built a plan at construction")
	}
	noErr(t, warm.Reset(0))
	if warm.dolph != nil {
		t.Fatal("Reset at the default hop built a plan")
	}

	hann, err := newEdgeAnalyzer(EdgeConfig{FrameSize: n, Shape: hannShape}, newEdgeWindowCache(edgeWindowCacheBytes))
	noErr(t, err)
	noErr(t, hann.Reset(1))
	hann.Feed(testSignal(400), func([]float32) {})
	hann.Finish(func([]float32) {})
	if hann.dolph != nil {
		t.Fatal("Hann analyzer built a Dolph plan")
	}
}

// TestEdgeLimitBins walks one analyzer through a sequence of limits: under each,
// Feed and Finish hand out exactly the first bins of the full row, bit for bit, with
// no capacity behind them. The limit survives Reset, Finish and a rejected call,
// never changes NumBins, and NumBins restores the full row. Set mid-stream, it
// applies from the next frame.
func TestEdgeLimitBins(t *testing.T) {
	const hop = 100
	sig := noiseSignal(1000, 3)
	a := newEdge(t, 256, dolphShape(86.4))
	full := a.NumBins()
	want, err := runEdge(a, hop, sig)
	noErr(t, err)

	limit, frames := full, 0
	check := func(power []float32) {
		if !slices.Equal(power, want[frames][:limit]) || cap(power) != limit {
			t.Fatalf("limit %d: frame %d is not exactly the first %d bins of the full row", limit, frames, limit)
		}
		frames++
	}
	for _, limit = range []int{77, 1, full} {
		noErr(t, a.LimitBins(limit))
		for _, bad := range []int{0, full + 1} {
			isInvalid(t, a.LimitBins(bad), fmt.Sprintf("LimitBins(%d)", bad))
		}
		sameInt(t, a.NumBins(), full, "NumBins under a limit")
		for range 2 { // the second stream runs after a Finish under the same limit
			noErr(t, a.Reset(hop))
			frames = 0
			a.Feed(sig, check)
			a.Finish(check)
			sameInt(t, frames, len(want), "frames under a limit")
		}
	}

	noErr(t, a.Reset(hop))
	frames = 0
	a.Feed(sig[:500], check)
	limit = 5
	noErr(t, a.LimitBins(limit))
	a.Feed(sig[500:], check)
	a.Finish(check)
	sameInt(t, frames, len(want), "frames with a limit set mid-stream")
}
