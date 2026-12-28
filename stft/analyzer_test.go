package stft

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// collectFrames feeds sig through a in the given chunk size and returns a clone
// of every frame's spectrum.
func collectFrames(a *Analyzer, sig []float32, chunk int) [][]complex64 {
	var frames [][]complex64
	for i := 0; i < len(sig); i += chunk {
		end := min(i+chunk, len(sig))
		a.Feed(sig[i:end], func(spec []complex64, _ []float32) {
			frames = append(frames, slices.Clone(spec))
		})
	}
	return frames
}

// TestAnalyzerMatchesWholeClip: streaming with no preroll produces the same
// per-frame spectra as the whole-clip NoPad Spectrum.
func TestAnalyzerMatchesWholeClip(t *testing.T) {
	const n, hop = 256, 64
	sig := testSignal(10 * n)
	p, err := New(Config{FrameSize: n, HopSize: hop})
	if err != nil {
		t.Fatal(err)
	}
	nf := p.NumFrames(len(sig), NoPad)
	whole := make([][]complex64, nf)
	for f := range whole {
		whole[f] = make([]complex64, p.NumBins())
	}
	p.Spectrum(whole, sig, NoPad)

	a, err := NewAnalyzer(Config{FrameSize: n, HopSize: hop})
	if err != nil {
		t.Fatal(err)
	}
	stream := collectFrames(a, sig, 100) // odd chunk
	if len(stream) != nf {
		t.Fatalf("streaming produced %d frames, want %d", len(stream), nf)
	}
	for f := range whole {
		for k := range whole[f] {
			dr := math.Abs(float64(real(stream[f][k]) - real(whole[f][k])))
			di := math.Abs(float64(imag(stream[f][k]) - imag(whole[f][k])))
			if !(dr <= 1e-3) || !(di <= 1e-3) { // fail-closed: a NaN operand fails, not passes
				t.Fatalf("frame %d bin %d: stream %v vs whole %v", f, k, stream[f][k], whole[f][k])
			}
		}
	}
}

// TestAnalyzerChunkInvariance: the frame spectra are bit-identical regardless of
// how the input is chunked (same buffer contents, same transform).
func TestAnalyzerChunkInvariance(t *testing.T) {
	const n, hop = 512, 128
	sig := testSignal(12 * n)
	ref := func() [][]complex64 {
		a, _ := NewAnalyzer(Config{FrameSize: n, HopSize: hop})
		return collectFrames(a, sig, len(sig)) // one shot
	}()
	for _, chunk := range []int{1, 7, 63, 129, 500, 4096} {
		a, _ := NewAnalyzer(Config{FrameSize: n, HopSize: hop})
		got := collectFrames(a, sig, chunk)
		if len(got) != len(ref) {
			t.Fatalf("chunk %d: %d frames, want %d", chunk, len(got), len(ref))
		}
		for f := range ref {
			if !slices.Equal(got[f], ref[f]) {
				t.Fatalf("chunk %d frame %d differs from one-shot (not bit-identical)", chunk, f)
			}
		}
	}
}

// TestAnalyzerInverseRoundTrip: with a rectangular window, Inverse(RFFT(frame))
// reproduces the frame within float32 tolerance.
func TestAnalyzerInverseRoundTrip(t *testing.T) {
	const n, hop = 256, 64
	a, err := NewAnalyzer(Config{FrameSize: n, HopSize: hop, Window: Rectangular})
	if err != nil {
		t.Fatal(err)
	}
	sig := testSignal(n)
	got := make([]float32, n)
	var ran bool
	a.Feed(sig, func(spec []complex64, _ []float32) {
		a.Inverse(got, spec)
		ran = true
	})
	if !ran {
		t.Fatal("no frame completed for a full-frame feed")
	}
	for i := range sig {
		if !(math.Abs(float64(got[i]-sig[i])) <= 1e-4) { // fail-closed on NaN
			t.Fatalf("round trip at %d: got %g want %g", i, got[i], sig[i])
		}
	}
}

func TestAnalyzerInFillAndReset(t *testing.T) {
	const n, hop = 128, 32
	a, err := NewAnalyzer(Config{FrameSize: n, HopSize: hop})
	if err != nil {
		t.Fatal(err)
	}
	if a.InFill() != 0 {
		t.Fatalf("fresh InFill = %d, want 0", a.InFill())
	}
	// Feed less than a frame: no callback, InFill tracks it.
	calls := 0
	a.Feed(make([]float32, hop), func([]complex64, []float32) { calls++ })
	if calls != 0 || a.InFill() != hop {
		t.Fatalf("partial feed: calls=%d InFill=%d, want 0 and %d", calls, a.InFill(), hop)
	}
	// Fill to a full frame: one callback, then buffer slides to n-hop.
	a.Feed(make([]float32, n-hop), func([]complex64, []float32) { calls++ })
	if calls != 1 {
		t.Fatalf("completing feed: calls=%d, want 1", calls)
	}
	if a.InFill() != n-hop {
		t.Fatalf("after one frame InFill = %d, want %d", a.InFill(), n-hop)
	}
	a.Reset()
	if a.InFill() != 0 {
		t.Fatalf("after Reset InFill = %d, want 0", a.InFill())
	}
}

func TestAnalyzerAccessors(t *testing.T) {
	a, err := NewAnalyzer(Config{FrameSize: 512, HopSize: 128})
	if err != nil {
		t.Fatal(err)
	}
	if a.FrameSize() != 512 || a.HopSize() != 128 || a.NumBins() != 257 {
		t.Errorf("accessors = %d/%d/%d, want 512/128/257", a.FrameSize(), a.HopSize(), a.NumBins())
	}
	if len(a.Window()) != 512 {
		t.Errorf("Window len = %d, want 512", len(a.Window()))
	}
}

// TestAnalyzerNumFramesMatchesPlan pins Analyzer.NumFrames to Plan.NumFrames (the
// single simd-owned frame-count formula the mel and spectrogram producers share)
// across every pad mode and a range of lengths, including empty and
// shorter-than-frame.
func TestAnalyzerNumFramesMatchesPlan(t *testing.T) {
	cfg := Config{FrameSize: 256, HopSize: 64}
	a, err := NewAnalyzer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	p, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, pad := range []PadMode{NoPad, PadZero, PadReflect} {
		for _, n := range []int{0, 1, 100, 255, 256, 257, 1000, 4096} {
			if got, want := a.NumFrames(n, pad), p.NumFrames(n, pad); got != want {
				t.Errorf("Analyzer.NumFrames(%d, %d) = %d, want %d (Plan)", n, pad, got, want)
			}
		}
	}
}

// TestAnalyzerResetClearsBuffer pins that Reset zeroes the analysis buffer (not
// just the fill counter): feed non-zero data short of a frame, Reset, and the
// backing buffer must be all zero. Removing clear(a.buf) from Reset turns this red.
func TestAnalyzerResetClearsBuffer(t *testing.T) {
	a, err := NewAnalyzer(Config{FrameSize: 128, HopSize: 32})
	if err != nil {
		t.Fatal(err)
	}
	in := make([]float32, 64) // less than a frame: no slide, no callback
	for i := range in {
		in[i] = float32(i + 1)
	}
	a.Feed(in, func([]complex64, []float32) { t.Fatal("no frame should complete for a partial feed") })
	if a.InFill() != 64 {
		t.Fatalf("InFill = %d, want 64", a.InFill())
	}
	a.Reset()
	if a.InFill() != 0 {
		t.Fatalf("after Reset InFill = %d, want 0", a.InFill())
	}
	for i, v := range a.buf {
		if v != 0 {
			t.Fatalf("Reset left buf[%d] = %g, want 0", i, v)
		}
	}
}

// TestAnalyzerFeedSpectrumMatchesFeed: Feed and FeedSpectrum share one buffer and
// one slide, so alternating them per chunk on a single stream yields the same
// frames, bit for bit, as feeding the whole signal through Feed.
func TestAnalyzerFeedSpectrumMatchesFeed(t *testing.T) {
	const n, hop = 256, 96
	sig := testSignal(5000)
	cfg := Config{FrameSize: n, HopSize: hop}
	ref, err := NewAnalyzer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	want := collectFrames(ref, sig, len(sig))

	a, err := NewAnalyzer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	var got [][]complex64
	for i, chunk := 0, 0; i < len(sig); i, chunk = i+7, chunk+1 {
		end := min(i+7, len(sig))
		if chunk%2 == 0 {
			a.Feed(sig[i:end], func(spec []complex64, _ []float32) {
				got = append(got, slices.Clone(spec))
			})
		} else {
			a.FeedSpectrum(sig[i:end], func(spec []complex64) {
				got = append(got, slices.Clone(spec))
			})
		}
	}
	if len(got) != len(want) {
		t.Fatalf("mixed feed produced %d frames, want %d", len(got), len(want))
	}
	for f := range want {
		if !slices.Equal(got[f], want[f]) {
			t.Fatalf("frame %d differs between mixed Feed/FeedSpectrum and one-shot Feed", f)
		}
	}
}

// TestAnalyzerLimitBins walks one analyzer through a sequence of limits: under
// each, Feed, FeedSpectrum and FeedPower hand out exactly the first bins of the full
// row, bit for bit, with no capacity behind them. The full row of FeedPower is the
// one Plan.PowerInto writes. The limit survives Reset and a rejected call, never
// changes NumBins, and NumBins restores the full row. Set with samples buffered, it
// applies from the next frame and leaves the framing alone.
func TestAnalyzerLimitBins(t *testing.T) {
	const n, hop = 256, 96
	sig := testSignal(5 * n)
	a, err := NewAnalyzer(Config{FrameSize: n, HopSize: hop})
	if err != nil {
		t.Fatal(err)
	}
	full := a.NumBins()
	var specs [][]complex64
	var powers [][]float32
	a.Feed(sig, func(spec []complex64, power []float32) {
		specs = append(specs, slices.Clone(spec))
		powers = append(powers, slices.Clone(power))
	})

	plan, err := New(Config{FrameSize: n, HopSize: hop})
	if err != nil {
		t.Fatal(err)
	}
	fused := make([]float32, len(powers)*full)
	plan.PowerInto(fused, sig, NoPad)

	for _, bins := range []int{77, 1, full} {
		if err := a.LimitBins(bins); err != nil {
			t.Fatal(err)
		}
		for _, bad := range []int{0, full + 1} {
			if err := a.LimitBins(bad); !errors.Is(err, ErrInvalidConfig) {
				t.Fatalf("LimitBins(%d) err = %v, want ErrInvalidConfig", bad, err)
			}
		}
		if a.NumBins() != full {
			t.Fatalf("limit %d: NumBins = %d, want %d", bins, a.NumBins(), full)
		}
		a.Reset()
		frames := 0
		a.Feed(sig, func(spec []complex64, power []float32) {
			if !slices.Equal(spec, specs[frames][:bins]) || !slices.Equal(power, powers[frames][:bins]) {
				t.Fatalf("limit %d: Feed frame %d is not the first %d bins of the full row", bins, frames, bins)
			}
			if cap(spec) != bins || cap(power) != bins {
				t.Fatalf("limit %d: capacity %d and %d reaches bins that were not computed", bins, cap(spec), cap(power))
			}
			frames++
		})
		if frames != len(specs) {
			t.Fatalf("limit %d: Feed gave %d frames, want %d", bins, frames, len(specs))
		}
		a.Reset()
		frames = 0
		a.FeedSpectrum(sig, func(spec []complex64) {
			if !slices.Equal(spec, specs[frames][:bins]) || cap(spec) != bins {
				t.Fatalf("limit %d: FeedSpectrum frame %d is not exactly the first %d bins of the full row", bins, frames, bins)
			}
			frames++
		})
		if frames != len(specs) {
			t.Fatalf("limit %d: FeedSpectrum gave %d frames, want %d", bins, frames, len(specs))
		}
		a.Reset()
		frames = 0
		a.FeedPower(sig, func(power []float32) {
			if !slices.Equal(power, fused[frames*full:][:bins]) || cap(power) != bins {
				t.Fatalf("limit %d: FeedPower frame %d is not exactly the first %d bins of Plan.PowerInto", bins, frames, bins)
			}
			frames++
		})
		if frames != len(specs) {
			t.Fatalf("limit %d: FeedPower gave %d frames, want %d", bins, frames, len(specs))
		}
	}

	a.Reset()
	frames, want := 0, full
	onFrame := func(_ []complex64, power []float32) {
		if !slices.Equal(power, powers[frames][:want]) {
			t.Fatalf("frame %d is not the first %d bins of the full row", frames, want)
		}
		frames++
	}
	a.Feed(sig[:300], onFrame) // one frame, and samples left over
	if err := a.LimitBins(5); err != nil {
		t.Fatal(err)
	}
	want = 5
	a.Feed(sig[300:], onFrame)
	if frames != len(powers) {
		t.Fatalf("a limit set mid-stream gave %d frames, want %d", frames, len(powers))
	}
}
