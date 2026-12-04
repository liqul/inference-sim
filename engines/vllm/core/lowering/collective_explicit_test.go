// Original to blis-vllm.
package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

func TestExplicitFlashInferCollectiveResolution(t *testing.T) {
	settings := vllmsettings.Of(engineconfig.Engine{Env: map[string]string{
		"VLLM_ALLREDUCE_USE_FLASHINFER": "1", "VLLM_FLASHINFER_ALLREDUCE_BACKEND": "trtllm",
	}})
	got := lowered(t, dense, settings)
	if got.Plan.Collectives.AllReduce != plan.AllReduceFlashInferTRTLLM || !got.Reported.SMAllReduce {
		t.Fatalf("explicit FlashInfer must reach the plan: %+v", got.Plan.Collectives)
	}
	if _, err := tryLower(t, wideTP, settings); err == nil {
		t.Fatal("single-node TRT-LLM must not price a group spanning nodes")
	}
	unset := lowered(t, dense, vllmsettings.Settings{})
	if unset.Plan.Collectives.AllReduce != plan.AllReduceUnstated {
		t.Fatal("explicit support must not change an unstated backend")
	}
}

func TestExplicitFlashInferDoesNotGuessMulticast(t *testing.T) {
	for _, value := range []string{"auto", "mnnvl", "unknown"} {
		settings := vllmsettings.Of(engineconfig.Engine{Env: map[string]string{
			"VLLM_ALLREDUCE_USE_FLASHINFER": "1", "VLLM_FLASHINFER_ALLREDUCE_BACKEND": value,
		}})
		if _, err := tryLower(t, dense, settings); err == nil {
			t.Errorf("backend %q must not be guessed", value)
		}
	}
}
