package gate

import (
	"slices"

	"github.com/tphakala/go-audio-dsp/internal/dspshared"
	"github.com/tphakala/go-audio-dsp/stft"
)

// LearnNoise measures a fixed per-bin noise floor from a noise-only excerpt and
// makes it the active floor, disabling the blind tracker. It is the primary path:
// hand it a clip's quiet lead-in or a user-selected noise region. samples must be
// at least FrameSize long (ErrNoiseTooShort); half a second or more gives a stable
// floor. It satisfies the denoiser.NoiseLearner capability, so a consumer holding
// a dsp.Processor can learn noise without depending on the concrete type. The
// whole-clip Plan the measurement needs is built on the first call and reused
// after; that Plan and the mean-power scratch are the only allocations. It must not
// run concurrently with streaming.
func (g *Gate) LearnNoise(samples []float32) error {
	if len(samples) < g.n {
		return ErrNoiseTooShort
	}
	if g.plan == nil {
		// Only the learned path needs the whole-clip Plan, so it is constructed here
		// rather than in New. Config.resolve already validated the geometry (New built
		// the streaming Analyzer from the same config), so this shares its window and
		// does not fail in practice; the wrapped error is returned for completeness.
		plan, err := stft.New(dspshared.STFTConfig(g.n, g.hop))
		if err != nil {
			return err
		}
		g.plan = plan
	}
	g.plan.MeanPowerInto(g.noiseBuf, samples)
	dspshared.CopyFloor(g.noiseBuf, g.noiseBuf) // apply the epsPower guard the transform leaves to the caller
	g.noise = g.noiseBuf
	g.learned = true
	return nil
}

// SetNoiseFloor sets the fixed per-bin noise power floor directly, disabling the
// blind tracker; it takes effect from the next frame and survives Flush and Reset.
// power must have FrameSize/2+1 values in the same scale NoiseFloor returns
// (|RFFT(hann*x)|^2), else ErrFloorMismatch. Because that scale matches the parent
// denoiser's NoiseProfile.Spectrum(), a caller can share one measurement across
// both methods. Passing nil returns to blind tracking, which warms up again as
// described at New.
func (g *Gate) SetNoiseFloor(power []float32) error {
	if power == nil {
		g.initNoiseSource() // back to blind tracking: reset the tracker, repoint noise
		return nil
	}
	if len(power) != g.bins {
		return ErrFloorMismatch
	}
	dspshared.CopyFloor(g.noiseBuf, power)
	g.noise = g.noiseBuf
	g.learned = true
	return nil
}

// NoiseFloor returns a copy of the learned per-bin noise power floor, or nil when
// the floor is estimated blind.
func (g *Gate) NoiseFloor() []float32 {
	if !g.learned {
		return nil
	}
	return slices.Clone(g.noiseBuf)
}
