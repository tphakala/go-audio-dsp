package mel

import "testing"

func TestEnumStrings(t *testing.T) {
	cases := []struct {
		got  string
		want string
	}{
		{Slaney.String(), "slaney"},
		{HTK.String(), "htk"},
		{MelScale(9).String(), "MelScale(9)"},
		{NormSlaney.String(), "slaney"},
		{NormNone.String(), "none"},
		{Norm(9).String(), "Norm(9)"},
		{InputPower.String(), "power"},
		{InputMagnitude.String(), "magnitude"},
		{InputReal.String(), "real"},
		{Input(9).String(), "Input(9)"},
		{LogNone.String(), "none"},
		{Log10.String(), "log10"},
		{LogNatural.String(), "natural"},
		{PowerLaw.String(), "powerlaw"},
		{Log(9).String(), "Log(9)"},
	}
	for _, tc := range cases {
		if tc.got != tc.want {
			t.Errorf("String() = %q, want %q", tc.got, tc.want)
		}
	}
}

// TestBuildEngineLimitsBins pins that the analyzer transforms only the bins the
// filterbank reads, for the default InputPower, and that an all-empty bank, which
// reads none, is still accepted.
func TestBuildEngineLimitsBins(t *testing.T) {
	cases := []struct {
		name string
		rows [][]float32
		want int
	}{
		{"sub-band", [][]float32{{0, 1, 0, 0, 0}, {0, 0, 1, 0, 0}}, 3},
		{"all-empty", [][]float32{{0, 0, 0, 0, 0}}, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fb, err := FilterbankFromRows(tc.rows)
			if err != nil {
				t.Fatal(err)
			}
			a, _, err := buildEngine(Config{SampleRate: 8, FrameSize: 8, Filterbank: fb})
			if err != nil {
				t.Fatal(err)
			}
			got := 0
			a.Feed(make([]float32, 8), func(_ []complex64, power []float32) { got = len(power) })
			if got != tc.want {
				t.Errorf("analyzer hands out %d bins, want %d", got, tc.want)
			}
		})
	}
}
