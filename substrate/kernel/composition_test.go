package latencykernel

import (
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
	"github.com/inference-sim/inference-sim/substrate/load"
)

func TestPrivateCompositionDoesNotPoolCheapAndExpensiveOps(t *testing.T) {
	k := Kernel{launchEager: 10 * time.Microsecond, launchEagerAllReduce: 20 * time.Microsecond, eagerTPReductions: 1}
	q := opLedger{k: &k}
	s := stepShape{ledger: &q, copies: 1}
	l := price.PlannedLayer{Count: 1}
	s.bill(&l, "GEMM", 1, false, 30e-6)
	s.bill(&l, "AR", 1, true, 2e-6)
	for _, c := range []struct {
		mode string
		a    float64
		want time.Duration
	}{{"", 1, 30}, {"op", 0, 18}, {"blend", 0, 0}, {"blend", .25, 7500}, {"blend", 1, 30}} {
		k.composition, k.blendAlpha = c.mode, c.a
		got := k.composeIssue(32*time.Microsecond, 30*time.Microsecond, 6*time.Microsecond, &q, 2)
		want := c.want * time.Microsecond
		if c.a == .25 {
			want = c.want * time.Nanosecond
		}
		if got != want {
			t.Fatalf("%v/%v: got %s want %s", c.mode, c.a, got, want)
		}
	}
}

func TestOpCompositionConservesDenseBF16AndPreservesDefault(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "qwen2.5-7b-instruct", "h100", 1, "tp: 2, pp: 1, dp: 1", func(l *plan.Lowered) {
		l.Plan.Graphs.Decode = plan.LaunchEager
		l.Plan.Graphs.Other = plan.LaunchEager
		l.Plan.Graphs.Ceiling = 0
		l.Plan.Graphs.Buckets = nil
	})
	stock := mustKernel(t, in)
	t.Setenv("BLIS_PRIVATE_EAGER_COMPOSITION", "op")
	opK := mustKernel(t, in)

	decode := decodeBatchOf(1, 512)
	prefill := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 512, Computed: 0, PromptLen: 512}}}
	for name, b := range map[string]kernel.Batch{"decode": decode, "prefill": prefill} {
		gotStock := stock.StepTime(b)
		gotOp := opK.StepTime(b)
		if gotOp.NoOverlap > gotStock.NoOverlap {
			t.Fatalf("%s: op composition (%v) must not exceed additive stock (%v)", name, gotOp.NoOverlap, gotStock.NoOverlap)
		}
		audit := opK.AuditComposition(b)
		if audit.StepNS != gotOp.NoOverlap.Nanoseconds() || audit.ExposedNS > audit.IssueNS || audit.Kernels <= 0 {
			t.Fatalf("%s: unexpected audit %+v vs step %v", name, audit, gotOp.NoOverlap)
		}
	}

	// Captured FULL decode must remain byte-identical regardless of BLIS_PRIVATE_EAGER_COMPOSITION.
	inGraph := planCase(t, d, "qwen2.5-7b-instruct", "h100", 1, "tp: 2, pp: 1, dp: 1", func(l *plan.Lowered) {
		l.Plan.Graphs.Decode = plan.LaunchGraph
		l.Plan.Graphs.Other = plan.LaunchEager
		l.Plan.Graphs.Ceiling = 1
		l.Plan.Graphs.Buckets = []int{1}
	})
	t.Setenv("BLIS_PRIVATE_EAGER_COMPOSITION", "")
	graphStock := mustKernel(t, inGraph)
	t.Setenv("BLIS_PRIVATE_EAGER_COMPOSITION", "op")
	graphOp := mustKernel(t, inGraph)
	if a, b := graphStock.StepTime(decode), graphOp.StepTime(decode); a.NoOverlap != b.NoOverlap || a.Overlap != b.Overlap {
		t.Fatalf("captured FULL decode changed under op composition: stock=%+v op=%+v", a, b)
	}
}
