package denoiser

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"testing"

	"github.com/tphakala/go-audio-dsp/internal/audiotest"
)

// noisePower returns one frame of exponentially distributed bin powers with
// per-bin mean level[k] (the statistics of a Gaussian noise periodogram).
func noisePower(rng *rand.Rand, level, dst []float32) {
	for k := range dst {
		dst[k] = level[k] * float32(rng.ExpFloat64())
	}
}

func dbRatio(a, b float32) float64 { return 10 * math.Log10(float64(a)/float64(b)) }

func TestMCRAConvergesAndTracksSteps(t *testing.T) {
	const bins, window = 64, 200
	rng := rand.New(rand.NewPCG(7, 8))
	level := make([]float32, bins)
	for k := range level {
		level[k] = 1e-4 * (1 + float32(k)/16)
	}
	m := newMCRA(bins, window, mcraOverlap)
	p := make([]float32, bins)
	// A cold start settles in the start-up average plus the roughly 60 frames of
	// the recursive average, well inside the first window. A bin whose minimum
	// started from an unlucky low frame would still be frozen here.
	for range window / 2 {
		noisePower(rng, level, p)
		m.update(p)
	}
	checkWithin := func(what string, tolMedian, tolMax float64) {
		t.Helper()
		errs := make([]float64, bins)
		for k := range errs {
			errs[k] = math.Abs(dbRatio(m.noise[k], level[k]))
		}
		sorted := slices.Clone(errs)
		slices.Sort(sorted)
		if med := sorted[bins/2]; med > tolMedian {
			t.Errorf("%s: median |error| %.2f dB > %.1f", what, med, tolMedian)
		}
		if mx := sorted[bins-1]; mx > tolMax {
			t.Errorf("%s: max |error| %.2f dB > %.1f", what, mx, tolMax)
		}
	}
	checkWithin("cold start", 1.0, 3.0)

	// +10 dB step. The gate closes until the two-buffer minimum forgets the old
	// level, which takes up to 2 windows when the step lands mid-window, then
	// the recursive average settles in ~60 frames: allow 3 windows.
	for k := range level {
		level[k] *= 10
	}
	for range 3 * window {
		noisePower(rng, level, p)
		m.update(p)
	}
	checkWithin("after +10 dB step", 1.5, 3.5)

	// -10 dB step: tracks down quickly too.
	for k := range level {
		level[k] /= 10
	}
	for range 2 * window {
		noisePower(rng, level, p)
		m.update(p)
	}
	checkWithin("after -10 dB step", 1.5, 3.5)
}

func TestMCRAIgnoresToneBurst(t *testing.T) {
	const bins, window = 64, 200
	rng := rand.New(rand.NewPCG(9, 10))
	level := make([]float32, bins)
	for k := range level {
		level[k] = 1e-4
	}
	m := newMCRA(bins, window, mcraOverlap)
	p := make([]float32, bins)
	for range 2 * window {
		noisePower(rng, level, p)
		m.update(p)
	}
	before := m.noise[20]
	for range window / 2 { // a +30 dB burst in bin 20 for half a window
		noisePower(rng, level, p)
		p[20] += 1000 * level[20]
		m.update(p)
	}
	if d := math.Abs(dbRatio(m.noise[20], before)); d > 0.5 {
		t.Errorf("bin 20 noise estimate moved %.2f dB during a +30 dB burst, want < 0.5", d)
	}
	// Neighbouring bins unaffected as well.
	if d := math.Abs(dbRatio(m.noise[21], level[21])); d > 3 {
		t.Errorf("bin 21 drifted %.2f dB", d)
	}
}

// TestMCRAFollowsInTimeNotFrames checks that the start-up and the recursive average
// span the same length of audio at every overlap from mcraOverlap up: a level step
// halfway through the start-up leaves the same estimate after the same time. Below
// mcraOverlap the tracker keeps the constants of mcraOverlap.
func TestMCRAFollowsInTimeNotFrames(t *testing.T) {
	estimate := func(overlap int) float32 {
		m := newMCRA(1, 1000, overlap)
		for range 6 * overlap / mcraOverlap { // half of the start-up
			m.update([]float32{1})
		}
		for range 26 * overlap / mcraOverlap { // the other half, then the recursive average
			m.update([]float32{3})
		}
		return m.noise[0]
	}
	want := estimate(mcraOverlap)
	for _, overlap := range []int{2 * mcraOverlap, 8 * mcraOverlap} {
		if got := estimate(overlap); math.Abs(dbRatio(got, want)) > 0.05 {
			t.Errorf("overlap %d: estimate %g after the same time, want %g as at overlap %d", overlap, got, want, mcraOverlap)
		}
	}
	if got, want := newMCRA(4, 10, 2), newMCRA(4, 10, mcraOverlap); !reflect.DeepEqual(got, want) {
		t.Errorf("tracker at overlap 2 = %+v, want that of overlap %d, %+v", got, mcraOverlap, want)
	}
}

// TestSetNoiseProfileNilStartsCold checks that clearing a profile starts the
// adaptive estimate afresh. The tracker does not run while a profile is set, so it
// would otherwise resume from the quiet noise it saw before, and the 20 dB louder
// noise that follows would pass as signal until the window minimum had rotated.
func TestSetNoiseProfileNilStartsCold(t *testing.T) {
	const sr = 48000
	d := mustDenoiser(t, Config{SampleRate: sr})
	quiet, loud := whiteNoise(sr, 0.001, 1), whiteNoise(sr, 0.01, 2)
	y, err := d.Process(quiet)
	if err != nil {
		t.Fatal(err)
	}
	if err := d.LearnNoise(quiet); err != nil {
		t.Fatal(err)
	}
	if err := d.SetNoiseProfile(nil); err != nil {
		t.Fatal(err)
	}
	y = append(y, runStream(t, d, loud, []int{4096})...)[sr:]
	if median, _ := binGains(d, loud[sr/10:], y[sr/10:]); median > -9 {
		t.Errorf("median bin changed by %.1f dB, want <= -9", median)
	}
}

func TestMCRAResetAndWindowFrames(t *testing.T) {
	m := newMCRA(4, 10, mcraOverlap)
	for range mcraStartFrames + 3 { // past the start-up, so every field has moved
		m.update([]float32{1, 1, 1, 1})
	}
	m.reset()
	if !reflect.DeepEqual(m, newMCRA(4, 10, mcraOverlap)) {
		t.Errorf("tracker after a reset = %+v, want the state of a new one", m)
	}
	for k, v := range m.noise { // what newMCRA's own reset must establish
		if v != epsPower || m.smin[k] != math.MaxFloat32 || m.stmp[k] != math.MaxFloat32 {
			t.Errorf("bin %d after a reset: noise %g, minima %g and %g", k, v, m.smin[k], m.stmp[k])
		}
	}
	params := ParamsFor(Medium)
	params.TrackWindowSec = 2
	d, err := New(Config{SampleRate: 48000, FrameSize: 1024, HopSize: 256, Params: &params})
	if err != nil {
		t.Fatal(err)
	}
	if d.tracker.window != 375 {
		t.Errorf("tracker window = %d frames, want 375 (2 s at hop 256, 48 kHz)", d.tracker.window)
	}
	// A frame with non-finite bins must not poison the tracker, during the
	// start-up or after it: state stays finite and the tracker keeps adapting.
	m = newMCRA(3, 10, mcraOverlap)
	bad := []float32{float32(math.NaN()), float32(math.Inf(1)), 1}
	m.update(bad)
	for range mcraStartFrames {
		m.update([]float32{1, 1, 1})
	}
	m.update(bad)
	for range 50 {
		m.update([]float32{2, 2, 2})
	}
	for k := range m.s {
		if !(m.s[k] < math.MaxFloat32) || !(m.smin[k] < math.MaxFloat32) || !(m.noise[k] < math.MaxFloat32) {
			t.Fatalf("bin %d: non-finite tracker state after a NaN frame", k)
		}
		if m.noise[k] < 1.5 {
			t.Errorf("bin %d: noise %g did not keep adapting after a NaN frame", k, m.noise[k])
		}
	}
}

// binGains returns the median over the bins of output over input power in dB, and
// how far the 99th percentile sits above it. The ratio does not depend on the noise
// colour. DC and Nyquist and their neighbours are left out.
func binGains(d *Denoiser, x, y []float32) (median, spread float64) {
	px, py := make([]float32, d.bins), make([]float32, d.bins)
	d.meanPower(px, x)
	d.meanPower(py, y)
	g := make([]float64, 0, d.bins)
	for k := 2; k < d.bins-2; k++ {
		g = append(g, dbRatio(py[k], px[k]))
	}
	slices.Sort(g)
	median = g[len(g)/2]
	return median, g[len(g)*99/100] - median
}

// TestAdaptiveStreamReducesStationaryNoise checks the first windows of a cold start
// as well as the settled tracker. A bin whose estimate froze low passes its noise
// nearly unattenuated until the minimum has rotated twice (4 s), a horizontal streak
// in a spectrogram; the total level barely shows it, the spread across bins does.
func TestAdaptiveStreamReducesStationaryNoise(t *testing.T) {
	const sr = 48000
	for _, tc := range []struct {
		name    string
		seed    uint64
		silence int // leading digital silence, samples; not on the hop grid
		hop     int // 0 is the default, FrameSize/4
	}{
		{"cold start", 30, 0, 0},
		// With its constants per frame, the tracker settles so low here that the median
		// bin loses only 4 dB, for the whole stream.
		{"small hop", 30, 0, 64},
		// This seed leaves a streak when the start-up averages 8 frames, enough for a
		// plain cold start but not for the frames that straddle the end of the silence.
		{"after digital silence", 179, sr/10 + 60, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x := whiteNoise(tc.silence+6*sr, 0.01, tc.seed)
			clear(x[:tc.silence])
			d := mustDenoiser(t, Config{SampleRate: sr, HopSize: tc.hop, Strength: Medium}) // no profile: adaptive
			y := runStream(t, d, x, []int{4096})
			audiotest.AssertFinite(t, "output", y)
			x, y = x[tc.silence:], y[tc.silence:]
			// The estimate is in use from its first frame. A tenth of a second is too short
			// for a bound on the spread.
			if median, _ := binGains(d, x[:sr/10], y[:sr/10]); median > -9 {
				t.Errorf("first 0.1 s: median bin changed by %.1f dB, want <= -9", median)
			}
			for _, span := range [][2]int{{sr / 2, 4 * sr}, {4 * sr, 6 * sr}} {
				median, spread := binGains(d, x[span[0]:span[1]], y[span[0]:span[1]])
				if median > -9 {
					t.Errorf("samples %d-%d: median bin changed by %.1f dB, want <= -9", span[0], span[1], median)
				}
				if spread > 3.5 {
					t.Errorf("samples %d-%d: the 99th percentile bin sits %.1f dB above the median, want <= 3.5", span[0], span[1], spread)
				}
			}
		})
	}
}

// TestAdaptiveStreamKeepsCallAtStart bounds what a call sounding from the first
// sample of a short clip loses while the start-up averages it into the noise. The
// bound is what limits mcraStartFrames from above.
func TestAdaptiveStreamKeepsCallAtStart(t *testing.T) {
	const sr, n = 48000, 48000 * 15 / 100
	x := whiteNoise(3*sr/2, 0.001, 77)
	for i := range n { // 3 to 5 kHz sweep over 0.15 s, 28 dB above the noise
		u := float64(i) / n
		phase := 2 * math.Pi * (3000 + 1000*u) * float64(i) / sr
		x[i] += float32(0.05 * math.Sin(math.Pi*u) * math.Sin(phase))
	}
	y, err := DenoiseWithProfile(x, nil, Config{SampleRate: sr, Strength: LightMedium})
	if err != nil {
		t.Fatal(err)
	}
	audiotest.AssertFinite(t, "output", y)
	if loss := rmsDB(x[:n]) - rmsDB(y[:n]); loss > 3.5 {
		t.Errorf("a call at the start of the clip lost %.1f dB, want <= 3.5", loss)
	}
}

// TestAdaptiveStreamKeepsCallsBetweenSilence feeds audio that a noise gate has cut to
// digital silence between calls. Past the start-up that silence must reach the
// tracker: skipping it would leave only the calls to learn from, and every one would
// be attenuated as noise. The first call is taken for noise: it fills the
// start-up.
func TestAdaptiveStreamKeepsCallsBetweenSilence(t *testing.T) {
	const sr, n = 48000, 48000 / 4
	x := make([]float32, 5*sr)
	for at := sr / 2; at < len(x); at += sr {
		toneAt(x, sr, at, at+n, 1500, 0.05)
	}
	y, err := DenoiseWithProfile(x, nil, Config{SampleRate: sr, Strength: Medium})
	if err != nil {
		t.Fatal(err)
	}
	audiotest.AssertFinite(t, "output", y)
	for at := 3 * sr / 2; at < len(x); at += sr {
		if loss := rmsDB(x[at:at+n]) - rmsDB(y[at:at+n]); loss > 0.5 {
			t.Errorf("the call at sample %d lost %.1f dB, want <= 0.5", at, loss)
		}
	}
}
