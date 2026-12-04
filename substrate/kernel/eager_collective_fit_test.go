package latencykernel

import (
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
)

func TestEagerCollectiveSplit(t *testing.T) {
	const root = "host_launch_eager_per_all_reduce"
	for _, tc := range []struct {
		name    string
		tp      int
		backend plan.AllReduceBackend
		values  map[string]float64
		want    int
	}{
		{"unset", 2, plan.AllReduceFlashInferTRTLLM, nil, 70},
		{"tp1", 1, plan.AllReduceFlashInferTRTLLM, map[string]float64{root: 11}, 70},
		{"generic", 2, plan.AllReduceFlashInferTRTLLM, map[string]float64{root: 11}, 82},
		{"specific", 2, plan.AllReduceFlashInferTRTLLM, map[string]float64{root: 11, root + "_flashinfer_trtllm": 17}, 100},
		{"custom", 2, plan.AllReduceCustom, map[string]float64{root: 11, root + "_custom": 13}, 88},
		{"other lane", 2, plan.AllReduceCustom, map[string]float64{root + "_flashinfer_trtllm": 17}, 70},
		{"explicit zero", 2, plan.AllReduceCustom, map[string]float64{root + "_custom": 0}, 49},
	} {
		t.Run(tc.name, func(t *testing.T) {
			entries := []coefficient.Entry{{Name: "host_launch_per_kernel", Value: 3.2}}
			for key, v := range tc.values {
				entries = append(entries, coefficient.Entry{Name: key, Value: v})
			}
			k := Kernel{launchEager: 7 * time.Microsecond, replayPerStep: 5 * time.Microsecond, allReduce: tc.backend,
				graphDecode: graphModeFull, uniformDecodeWidth: 1, captureTokens: 1,
				plan: &price.Plan{TotalKernels: 10, Layers: []price.PlannedLayer{{Count: 3, Collectives: []price.PlannedCollective{
					{Op: model.OpAllReduce, Group: price.GroupTP}, {Op: model.OpAllGather, Group: price.GroupTP}, {Op: model.OpAllReduce, Group: price.GroupDCP},
				}}}}}
			k.layout.TP = tc.tp
			if err := k.liftEagerReductions(coeffs(t, entries)); err != nil {
				t.Fatal(err)
			}
			b := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 1, Computed: 100, PromptLen: 100}}}
			if got := k.targetHost(b, 0); got != 5*time.Microsecond {
				t.Fatalf("full = %v", got)
			}
			b.Reqs = append(b.Reqs, b.Reqs[0])
			if got := k.targetHost(b, 0); got != time.Duration(tc.want)*time.Microsecond {
				t.Fatalf("past capture = %v want %d us", got, tc.want)
			}
			k.graphDecode = graphModeEager
			if got := k.targetHost(b, 0); got != time.Duration(tc.want)*time.Microsecond {
				t.Fatalf("eager = %v", got)
			}
			base, with := k.modeHost(graphModePiecewise, 10), k.modeHost(graphModePiecewise, 20)
			if base != with {
				t.Fatal("piecewise depends on launch count")
			}
		})
	}
}
