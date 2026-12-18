package sqscheduler

import (
	"context"
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// One blocked slot makes the entire dispatch order deterministic. Both the
// wide stage and the successor chain normally keep that slot until completion.
func TestSQDispatchInterval(t *testing.T) {
	for _, tc := range []struct {
		name, n, want string
	}{
		{"strict", "0", "FFFFFFFBBB"},
		{"invalid", "1", "FFFFFFFBBB"},
		{"everyThird", "3", "FFBFFBFFBF"},
		{"alternate", "2", "FBFBFBFFFF"},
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
