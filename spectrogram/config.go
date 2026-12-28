package spectrogram

import (
	"fmt"
	"math"

	"github.com/tphakala/go-audio-dsp/stft"

	simdf32 "github.com/tphakala/simd/f32"
)

// Scale selects how a frame's magnitude-squared power |X|^2 is mapped to an
// output value. The zero value is Magnitude.
type Scale int

const (
	// Magnitude is the window-normalized amplitude sqrt(|X|^2 * norm), the square
	// root of Power, so Magnitude and Power describe the same spectrum on
	// different axes.
	Magnitude Scale = iota
	// Power is the window-normalized power |X|^2 * norm, where norm = 1/sum(w^2)
	// removes the analysis window's energy so the value does not depend on the
	// window shape.
	Power
	// DB is the decibel power 10*log10(|X|^2 * norm) + GainDB, with a floor near
	// -200 dB so silence never yields negative infinity, optionally clamped to a
	// DynamicRangeDB window (see Config). Because the value is capped at GainDB
	// (0 dBFS shifted by the gain) when a dynamic range is set, a tone that falls
	// between two bins can reach the cap and be clipped there; that is expected.
	DB
)

// valid reports whether s is a defined scale.
func (s Scale) valid() bool { return s >= Magnitude && s <= DB }

// String returns the scale name.
func (s Scale) String() string {
	switch s {
	case Magnitude:
		return "magnitude"
	case Power:
		return "power"
	case DB:
		return "db"
	}
	return fmt.Sprintf("Scale(%d)", int(s))
}

// dbFloorPower is the floor applied to window-normalized power before the log in
// the DB scale, so an empty or near-silent bin maps to a finite ~-200 dB
// (10*log10(1e-20)) rather than negative infinity. It is far below any
// practical DynamicRangeDB (well under 200 dB), so in practice it does not
// override the configured clamp.
const dbFloorPower = 1e-20

// Config configures a Spectrogram or ColumnSource: the short-time transform
// (shared with package stft), the value scale, and the frequency sub-range.
type Config struct {
	// SampleRate in Hz; required (> 0). Used only to map MinHz/MaxHz to bins and
	// to report BinHz; the transform itself is sample-rate agnostic.
	SampleRate int
	// FrameSize is the FFT length in samples, a power of two >= 2 (the stft
	// FrameSize). Named to match stft.Config.
	FrameSize int
	// HopSize is the frame advance in samples, in [1, FrameSize]. 0 selects
	// FrameSize/4 (75% overlap), matching stft.
	HopSize int
	// Window selects the analysis window; the zero value is Hann (periodic).
	// Ignored when CustomWindow is non-nil.
	Window stft.Window
	// Scale selects the output value mapping; the zero value is Magnitude.
	Scale Scale
	// GainDB is added to the DB scale (BirdNET-Go uses 3). It is the top of the
	// displayed dB range when DynamicRangeDB > 0. Ignored for Magnitude and Power.
	GainDB float64
	// DynamicRangeDB, when > 0, clamps the DB scale to [GainDB-DynamicRangeDB,
	// GainDB] (BirdNET-Go uses 100). 0 applies no clamp. Ignored for Magnitude
	// and Power. Must be >= 0.
	DynamicRangeDB float64
	// MinHz and MaxHz select the output frequency sub-range: rows cover the bins
	// whose center frequency lies in [MinHz, MaxHz]. MinHz 0 starts at DC. MaxHz
	// 0, or any positive value at or above Nyquist, is treated as Nyquist; a
	// negative MaxHz is rejected. MinHz must be < the effective MaxHz.
	MinHz, MaxHz float64
	// CustomWindow, when non-nil, is the exact analysis window and overrides
	// Window; its length must equal the effective WindowLength (FrameSize when
	// WindowLength is 0). It is copied at construction. Use it for a
	// parameterized window such as stft.DolphChebyshev. The window-energy
	// normalization is computed from the window actually used, so its overall
	// scale does not change the output, as long as the scaled power spectrum and
	// 1/sum(w^2) stay finite and nonzero in float32.
	CustomWindow []float32
	// WindowLength is the analysis window length in samples, in [1, FrameSize];
	// 0 selects FrameSize. A shorter window is zero-padded into the FrameSize
	// frame per WindowAlign (stft.Config.WindowLength), so Bins, BinHz and the
	// framing grid stay FrameSize.
	WindowLength int
	// WindowAlign places a window shorter than FrameSize inside the frame; the
	// zero value is stft.AlignCenter.
	WindowAlign stft.WindowAlign
}

// stftConfig projects the transform fields onto an stft.Config. FrameSize,
// HopSize and the window fields are validated by stft when the engine is built.
func (c Config) stftConfig() stft.Config {
	return stft.Config{
		FrameSize:    c.FrameSize,
		HopSize:      c.HopSize,
		Window:       c.Window,
		CustomWindow: c.CustomWindow,
		WindowLength: c.WindowLength,
		WindowAlign:  c.WindowAlign,
	}
}

// validate checks the spectrogram-specific fields. FrameSize, HopSize and the
// window fields (Window, CustomWindow, WindowLength, WindowAlign) are left to
// stft.NewAnalyzer, which wraps the same ErrInvalidConfig.
func (c Config) validate() error {
	if c.SampleRate <= 0 {
		return fmt.Errorf("%w: SampleRate must be > 0, got %d", ErrInvalidConfig, c.SampleRate)
	}
	if !c.Scale.valid() {
		return fmt.Errorf("%w: unknown Scale %d", ErrInvalidConfig, int(c.Scale))
	}
	if math.IsNaN(c.GainDB) || math.IsInf(c.GainDB, 0) {
		return fmt.Errorf("%w: GainDB must be finite, got %g", ErrInvalidConfig, c.GainDB)
	}
	if math.IsNaN(c.DynamicRangeDB) || math.IsInf(c.DynamicRangeDB, 0) || c.DynamicRangeDB < 0 {
		return fmt.Errorf("%w: DynamicRangeDB must be a finite value >= 0, got %g", ErrInvalidConfig, c.DynamicRangeDB)
	}
	return validateHzRange(c.MinHz, c.MaxHz)
}

// validateHzRange checks the MinHz and MaxHz fields of a Config or FitConfig on
// their own; binRange checks them against the sample rate and frame size.
func validateHzRange(minHz, maxHz float64) error {
	if math.IsNaN(minHz) || math.IsInf(minHz, 0) || minHz < 0 {
		return fmt.Errorf("%w: MinHz must be a finite value >= 0, got %g", ErrInvalidConfig, minHz)
	}
	if math.IsNaN(maxHz) || maxHz < 0 {
		return fmt.Errorf("%w: MaxHz must be >= 0 (0 means Nyquist), got %g", ErrInvalidConfig, maxHz)
	}
	return nil
}

// binRange resolves a validated [minHz, maxHz] range to the bin range [lo, hi)
// whose centre frequencies lie in it, for a transform of frameSize samples at
// sampleRate with numBins bins. A maxHz of 0 or above Nyquist is Nyquist. It
// returns an error wrapping ErrInvalidConfig when the range is empty. Only
// sampleRate, frameSize and the two limits enter, so it holds at any sample rate.
func binRange(sampleRate, frameSize, numBins int, minHz, maxHz float64) (lo, hi int, err error) {
	binHz := float64(sampleRate) / float64(frameSize)
	nyquist := float64(sampleRate) / 2

	if maxHz <= 0 || maxHz > nyquist {
		maxHz = nyquist
	}
	// This check must precede the float-to-int conversions below: it bounds minHz
	// by maxHz <= nyquist, so both conversions stay within numBins whatever finite
	// minHz the caller passes.
	if minHz >= maxHz {
		return 0, 0, fmt.Errorf("%w: MinHz %g must be < MaxHz %g (effective, clamped to Nyquist %g)", ErrInvalidConfig, minHz, maxHz, nyquist)
	}

	// Include every bin whose center frequency lies in [MinHz, maxHz]. The small
	// epsilon absorbs floating-point rounding so an exact bin frequency is not
	// dropped by a hair.
	const eps = 1e-9
	lo = int(math.Ceil(minHz/binHz - eps))
	hi = int(math.Floor(maxHz/binHz+eps)) + 1
	lo = max(lo, 0)
	hi = min(hi, numBins)
	if lo >= hi {
		return 0, 0, fmt.Errorf("%w: frequency range [%g, %g] Hz selects no bins at FrameSize %d, SampleRate %d", ErrInvalidConfig, minHz, maxHz, frameSize, sampleRate)
	}
	return lo, hi, nil
}

// scaler maps a frame's magnitude-squared power (at least hi bins, Analyzer-owned)
// to one output column over the selected bin sub-range [lo, hi), in the
// configured scale. It is shared by the whole-clip and streaming engines, so
// both produce identical columns. Fit uses only the DB path.
type scaler struct {
	scale  Scale
	lo, hi int     // output covers power[lo:hi]; hi-lo == bins
	binHz  float64 // frequency spacing of one bin, SampleRate/FrameSize
	norm   float32 // window-energy normalization, 1/sum(w^2)
	// DB-scale precompute (see newScaler and apply): the window norm folds into
	// the dB stage as one additive constant plus a pre-divided power floor. A
	// zero-energy window (norm == 0) folds with norm treated as 1.
	dbAddConst float32 // GainDB + 10*log10(norm), norm treated as 1 when norm <= 0
	dbFloor    float32 // dbFloorPower / norm, norm treated as 1 when norm <= 0
	clamp      bool
	clampLo    float32
	clampHi    float32
}

// bins returns the number of output rows (frequency bins) per column.
func (sc *scaler) bins() int { return sc.hi - sc.lo }

// newScaler resolves the bin sub-range and the window normalization for cfg
// against an already-built analyzer (its NumBins and resolved window).
func newScaler(cfg Config, a *stft.Analyzer) (scaler, error) {
	binHz := float64(cfg.SampleRate) / float64(a.FrameSize())
	lo, hi, err := binRange(cfg.SampleRate, a.FrameSize(), a.NumBins(), cfg.MinHz, cfg.MaxHz)
	if err != nil {
		return scaler{}, err
	}

	var sumSq float64
	for _, w := range a.Window() {
		sumSq += float64(w) * float64(w)
	}
	norm := 0.0
	if sumSq > 0 {
		norm = 1 / sumSq
	}

	sc := scaler{
		scale: cfg.Scale,
		lo:    lo,
		hi:    hi,
		binHz: binHz,
		norm:  float32(norm),
	}
	if cfg.Scale == DB {
		// Fold the window-energy normalization into the dB stage so apply runs one
		// fewer full-array pass: the per-bin Scale-by-norm becomes a single
		// additive constant, from the identity
		//   10*log10(power*norm) + GainDB == 10*log10(power) + (GainDB + 10*log10(norm)).
		// The finite floor moves with it: flooring the raw power at dbFloorPower/norm
		// yields the same post-log value as flooring power*norm at dbFloorPower.
		//
		// A degenerate zero-energy window (sum(w^2) == 0, so norm == 0; reachable via
		// HannSymmetric at FrameSize 2) makes the transform identically zero, so fold
		// with nf = 1 (no normalization) there: every bin then floors to the same
		// finite value the pre-fold Scale-then-floor path gave, not 10*log10(0) = -Inf.
		nf := norm
		if nf <= 0 {
			nf = 1
		}
		sc.dbAddConst = float32(cfg.GainDB + 10*math.Log10(nf))
		sc.dbFloor = float32(dbFloorPower / nf)
		if cfg.DynamicRangeDB > 0 {
			sc.clamp = true
			sc.clampHi = float32(cfg.GainDB)
			sc.clampLo = float32(cfg.GainDB - cfg.DynamicRangeDB)
		}
	}
	return sc, nil
}

// newDBScaler returns the scaler Fit uses: the DB scale over the bins [lo, hi),
// binHz apart, with a finite power floor, gainDB added and no display clamp. The
// power it reads is already level-normalized by the producer, so there is no
// window-energy term (dbAddConst carries the gain alone). It reuses apply's DB
// path, so the floor constant and the Clamp, Log10, Affine order are the ones
// Spectrogram uses.
func newDBScaler(lo, hi int, binHz, gainDB float64) scaler {
	return scaler{
		scale:      DB,
		lo:         lo,
		hi:         hi,
		binHz:      binHz,
		dbAddConst: float32(gainDB),
		dbFloor:    dbFloorPower,
	}
}

// buildEngine validates cfg and builds the pieces both producers share: a
// streaming stft.Analyzer and the resolved scaler. New and NewColumnSource call
// it so construction and validation live in one place.
func buildEngine(cfg Config) (*stft.Analyzer, scaler, error) {
	if err := cfg.validate(); err != nil {
		return nil, scaler{}, err
	}
	a, err := stft.NewAnalyzer(cfg.stftConfig())
	if err != nil {
		return nil, scaler{}, err
	}
	sc, err := newScaler(cfg, a)
	if err != nil {
		return nil, scaler{}, err
	}
	// apply reads nothing at or above hi, so the analyzer need not compute it. This
	// cannot fail: binRange returns 1 <= hi <= NumBins.
	_ = a.LimitBins(sc.hi)
	return a, sc, nil
}

// apply writes one output column into dst (length sc.bins()) from a frame's
// magnitude-squared power (at least hi bins, of which power[lo:hi] is the selected
// sub-range). dst and power must not alias. Every stage runs through simd, with
// scalar fallbacks under SIMD_DISABLE=all.
func (sc *scaler) apply(dst, power []float32) {
	src := power[sc.lo:sc.hi]
	switch sc.scale {
	case Power:
		simdf32.Scale(dst, src, sc.norm)
	case Magnitude:
		simdf32.Scale(dst, src, sc.norm)
		simdf32.Sqrt(dst, dst)
	case DB:
		// norm is folded into dbFloor and dbAddConst (see newScaler): the raw power
		// reads straight into the floor Clamp, dropping the old leading Scale-by-norm
		// pass (#41), and the 10*x and +const tail fold into one Affine pass (#42).
		// Three mandatory passes remain (Clamp, Log10, Affine); four with the display
		// clamp.
		simdf32.Clamp(dst, src, sc.dbFloor, math.MaxFloat32) // floor so log10 is finite
		simdf32.Log10(dst, dst)                              // log10(power)
		// 10*log10(power) + (GainDB + 10*log10(norm)) in one pass. Affine rounds the
		// multiply and the add separately, so it is bit-identical to the old
		// Scale-then-AddScalar pair on every dispatch tier and keeps batch (ComputeInto)
		// and streaming (ColumnSource) output identical.
		simdf32.Affine(dst, dst, 10, sc.dbAddConst)
		if sc.clamp {
			simdf32.Clamp(dst, dst, sc.clampLo, sc.clampHi)
		}
	}
}

// binHzOf returns the center frequency in Hz of output row i (0-based within the
// selected sub-range).
func (sc *scaler) binHzOf(i int) float64 { return float64(sc.lo+i) * sc.binHz }
