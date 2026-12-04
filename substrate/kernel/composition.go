package latencykernel

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
)

type CompositionOp struct {
	Kind          string
	Copies, Units int
	Reduction     bool
	DeviceUS      float64
}

type CompositionBasis struct {
	Ops                                              []CompositionOp
	DeviceNS, IssueNS, DispatchNS, ExposedNS, StepNS int64
	Kernels                                          int
}

type opLedger struct {
	k                      *Kernel
	device, issue, exposed float64
	units                  int
}

func (k *Kernel) configureComposition() error {
	v := os.Getenv("BLIS_PRIVATE_EAGER_COMPOSITION")
	if v == "" || v == "add" {
		return nil
	}
	if v == "op" {
		k.composition = v
		return nil
	}
	if a, ok := strings.CutPrefix(v, "blend:"); ok {
		f, e := strconv.ParseFloat(a, 64)
		if e == nil && f >= 0 && f <= 1 {
			k.composition, k.blendAlpha = "blend", f
			return nil
		}
	}
	return fmt.Errorf("invalid eager composition %q", v)
}

func (s *stepShape) bill(l *price.PlannedLayer, kind string, units int, ar bool, seconds float64) {
	q := s.ledger
	if q == nil || s.copies == 0 || l.Count == 0 || (units == 0 && seconds == 0) {
		return
	}
	if seconds < -1e-12 || !isFiniteCost(seconds) {
		panic(fmt.Sprintf("unaccountable %s device=%v", kind, seconds))
	}
	seconds = math.Max(0, seconds)
	issue := q.k.launchEager.Seconds()
	if ar && q.k.eagerTPReductions != 0 {
		issue = q.k.launchEagerAllReduce.Seconds()
	}
	copies := l.Count * s.copies
	charge := float64(units) * issue
	q.device += float64(copies) * seconds
	q.issue += float64(copies) * charge
	q.units += copies * units
	q.exposed += float64(copies) * math.Max(charge-seconds, 0)
	if a := q.k.audit; a != nil {
		a.Ops = append(a.Ops, CompositionOp{kind, copies, units, ar, seconds * 1e6})
	}
}

func isFiniteCost(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

func (k *Kernel) billElements(l *price.PlannedLayer, s *stepShape, head bool) {
	for _, o := range l.ElementOps {
		if o.ContextIndex >= 0 && l.Context[o.ContextIndex].PrefillOnly && s.prefillRequests == 0 {
			continue
		}
		rows := s.tokensF / k.tp
		if o.Replicated {
			rows = s.tokensF
			if o.TokenSharded && k.layout.ModelSequenceParallel {
				rows = s.spRows
			}
		}
		if head && !o.Replicated {
			rows = 0
		} // priceHead bills only replicated rows
		d := o.Bytes * rows
		var compute float64
		if o.MHCIndex >= 0 {
			j := o.MHCIndex
			var replaced float64
			compute, replaced = k.mhcSeconds(&price.PlannedLayer{MHC: l.MHC[j : j+1]}, s, k.layout.ModelSequenceParallel)
			d = math.Max(0, d-replaced)
		}
		if o.ContextIndex >= 0 {
			j := o.ContextIndex
			d += k.contextBytes(&price.PlannedLayer{Context: l.Context[j : j+1]}, s)
		}
		s.bill(l, "elementwise", 1, false, compute+d/k.hbmBytesPerSecond)
	}
}

func (k *Kernel) composeIssue(device, issue, dispatch time.Duration, q *opLedger, units int) time.Duration {
	exposed := issue
	if q != nil {
		if math.Abs(q.device-device.Seconds()) > 1e-8 || math.Abs(q.issue-issue.Seconds()) > 1e-8 || q.units != units {
			panic(fmt.Sprintf("nonconserving op ledger: device %.9g vs %.9g, issue %.9g vs %.9g, units %d vs %d", q.device, device.Seconds(), q.issue, issue.Seconds(), q.units, units))
		}
	}
	switch k.composition {
	case "op":
		exposed = time.Duration(math.Round(q.exposed * 1e9))
	case "blend":
		exposed = issue - time.Duration(math.Round((1-k.blendAlpha)*float64(min(device, issue))))
	}
	if a := k.audit; a != nil {
		a.DeviceNS = int64(device)
		a.IssueNS = int64(issue)
		a.DispatchNS = int64(dispatch)
		a.ExposedNS = int64(exposed)
		a.Kernels = units
	}
	return exposed
}

// AuditComposition returns the per-op composition breakdown for b without mutating k.
func (k *Kernel) AuditComposition(b kernel.Batch) CompositionBasis {
	q := *k
	var a CompositionBasis
	q.audit = &a
	a.StepNS = q.StepTime(b).NoOverlap.Nanoseconds()
	return a
}

// AuditLaunchSlope returns the composition breakdown for b with eager launch set to us microseconds.
func (k *Kernel) AuditLaunchSlope(b kernel.Batch, us int) CompositionBasis {
	q := *k
	q.launchEager = time.Duration(us) * time.Microsecond
	return q.AuditComposition(b)
}
