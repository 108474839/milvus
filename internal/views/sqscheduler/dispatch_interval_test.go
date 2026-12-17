package sqscheduler

import (
	"context"
	"strconv"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func classSamples(t *testing.T, m prometheus.Metric) int {
	t.Helper()
	var p dto.Metric
	require.NoError(t, m.Write(&p))
	if p.Counter != nil {
		return int(p.Counter.GetValue())
	}
	return int(p.GetHistogram().GetSampleCount())
}

// One blocked slot makes the entire dispatch order deterministic. Both the
// wide stage and the successor chain normally keep that slot until completion.
func TestSQDispatchInterval(t *testing.T) {
	for _, tc := range []struct {
		name, n, want string
		turns         int
	}{
		{"strict", "0", "FFFFFFFBBB", 0},
		{"invalid", "1", "FFFFFFFBBB", 0},
		{"everyThird", "3", "FFBFFBFFBF", 3},
		{"alternate", "2", "FBFBFBFFFF", 3},
	} {
		for _, chain := range []bool{false, true} {
			t.Run(tc.name+"/chain="+strconv.FormatBool(chain), func(t *testing.T) {
				setExecutionSlots(t, "1")
				cfg := &paramtable.Get().QueryViewCfg
				temporaryConfig(t, &cfg.BackgroundSearchUsers, "batch")
				temporaryConfig(t, &cfg.BackgroundDispatchInterval, tc.n)
				m := metrics.QueryNodeSQScheduler
				s := NewSQScheduler(861, m)
				t.Cleanup(s.Close)
				order := make(chan byte, 10)
				gate := make(chan struct{}, 1)
				defer close(gate)
				started := make(chan int, 1)
				busy := newPollHandle(t, s)
				require.NoError(t, busy.submit([]*stageRequest{blockingRead(busy.ctx, "query", 1, started, gate)}))
				receive(t, started)
				fg := backgroundTestHandle(t, s, "search", "online")
				bg := backgroundTestHandle(t, s, "search", "batch")
				var build func(*SQHandle, byte, int) *stageRequest
				build = func(h *SQHandle, id byte, n int) *stageRequest {
					width := n
					if chain {
						width = 1
					}
					r := newStageRequest(h.ctx, "search", width)
					r.visit = func(context.Context, int) error { order <- id; return nil }
					if chain && n > 1 {
						r.then(func() *stageRequest { return build(h, id, n-1) })
					}
					return r
				}
				samples := func() []int {
					return []int{
						classSamples(t, m.BackgroundTurns.WithLabelValues("861")),
						classSamples(t, m.ClassQueueWait.WithLabelValues("861", "background").(prometheus.Metric)),
						classSamples(t, m.ClassExecution.WithLabelValues("861", "background").(prometheus.Metric)),
						classSamples(t, m.ClassRequests.WithLabelValues("861", "background", "completed")),
						classSamples(t, m.ClassRequests.WithLabelValues("861", "foreground", "completed")),
					}
				}
				before := samples()
				require.NoError(t, bg.submit([]*stageRequest{build(bg, 'B', 3)}))
				require.NoError(t, fg.submit([]*stageRequest{build(fg, 'F', 7)}))
				gate <- struct{}{}
				for _, h := range []*SQHandle{busy, fg, bg} {
					receive(t, h.run.done)
					require.NoError(t, h.run.err)
				}
				got := make([]byte, len(tc.want))
				for i := range got {
					got[i] = receive(t, order)
				}
				require.Equal(t, tc.want, string(got))
				after := samples()
				for i := range after {
					after[i] -= before[i]
				}
				require.Equal(t, []int{tc.turns, 3, 3, 1, 2}, after)
			})
		}
	}
}

func TestSQDispatchIntervalEligibility(t *testing.T) {
	cfg := &paramtable.Get().QueryViewCfg
	temporaryConfig(t, &cfg.BackgroundDispatchInterval, "3")
	q := newHandlePendingQueue()
	s := &SQScheduler{queue: q, foregroundStreak: 2}
	bg := newStageRequest(t.Context(), "search", 1)
	bg.owner = &SQHandle{background: true, rank: 1}
	bg.gpu = true
	q.push(bg)
	require.Nil(t, s.backgroundDueLocked(false))
	require.Same(t, bg.entries[0], s.backgroundDueLocked(true))
	temporaryConfig(t, &cfg.BackgroundDispatchInterval, "0")
	require.Nil(t, s.backgroundDueLocked(true))
	temporaryConfig(t, &cfg.BackgroundDispatchInterval, "2")
	require.Same(t, bg.entries[0], s.backgroundDueLocked(true))
	require.True(t, q.remove(bg.entries[0]))
	require.Nil(t, s.backgroundDueLocked(true))
	fg := newStageRequest(t.Context(), "query", 1)
	fg.owner = &SQHandle{}
	s.acquireLocked(fg)
	require.Zero(t, s.foregroundStreak)
}

func TestSQDispatchIntervalAdmissionCounters(t *testing.T) {
	setExecutionSlots(t, "1")
	cfg := &paramtable.Get().QueryNodeCfg
	temporaryConfig(t, &cfg.MaxQueueWaitRatio, "1")
	temporaryConfig(t, &cfg.MaxQueueWait, "1s")
	temporaryConfig(t, &cfg.QueueWaitSustainWindow, "0")
	temporaryConfig(t, &paramtable.Get().QueryViewCfg.BackgroundSearchUsers, "batch")
	m := metrics.QueryNodeSQScheduler
	s := NewSQScheduler(862, m)
	t.Cleanup(s.Close)
	gate, entered := make(chan struct{}), make(chan int, 1)
	defer close(gate)
	busy := newPollHandle(t, s)
	require.NoError(t, busy.submit([]*stageRequest{blockingRead(busy.ctx, "query", 1, entered, gate)}))
	receive(t, entered)
	head := backgroundTestHandle(t, s, "search", "batch")
	tail := backgroundTestHandle(t, s, "search", "batch")
	count := func(outcome string) int {
		return classSamples(t, m.ClassRequests.WithLabelValues("862", "background", outcome))
	}
	rejected, canceled := count("rejected"), count("canceled")
	require.NoError(t, head.submit([]*stageRequest{blockingRead(head.ctx, "search", 2, entered, gate)}))
	s.mu.Lock()
	head.run.waitingSince = time.Now().Add(-700 * time.Millisecond)
	s.mu.Unlock()
	require.Error(t, tail.submit([]*stageRequest{blockingRead(tail.ctx, "search", 1, entered, gate)}))
	head.Close()
	receive(t, head.run.done)
	require.Equal(t, rejected+1, count("rejected"))
	require.Equal(t, canceled+1, count("canceled"))
}
