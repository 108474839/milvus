//go:build test && dynamic

package sqscheduler

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// The first scan starts only after both handles have queued all segments.
// A single slot exercises both the dispatcher and the inline path.
func TestSQScanTurns(t *testing.T) {
	for _, tc := range []struct{ name, users, want string }{
		{"default", "", "abcABC"},
		{"background", "batch", "aAbBcC"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setExecutionSlots(t, "1")
			temporaryConfig(t, &paramtable.Get().QueryViewCfg.BackgroundSearchUsers, tc.users)
			s := NewSQScheduler(864, metrics.QueryNodeSQScheduler)
			t.Cleanup(s.Close)
			gate, entered := make(chan struct{}, 1), make(chan int, 1)
			defer close(gate)
			busy := newPollHandle(t, s)
			require.NoError(t, busy.submit([]*stageRequest{blockingRead(busy.ctx, "query", 1, entered, gate)}))
			receive(t, entered)
			order := make(chan byte, 6)
			var handles []*SQHandle
			for i, base := range []byte{'a', 'A'} {
				h := backgroundTestHandle(t, s, "search", "batch")
				r := indexedSearch(t, 1, 2, 3)
				r.ctx = h.ctx
				// Different read times forbid merging but preserve the segment order.
				r.search.req.Req.MvccTimestamp = uint64(i + 1)
				r.search.compat = makeNQSignature(r.search.req, nil)
				r.visit = func(_ context.Context, j int) error { order <- base + byte(j); return nil }
				require.NoError(t, h.submit([]*stageRequest{r}))
				handles = append(handles, h)
			}
			gate <- struct{}{}
			for _, h := range handles {
				receive(t, h.run.done)
				require.NoError(t, h.run.err)
			}
			var got []byte
			for range 6 {
				got = append(got, receive(t, order))
			}
			require.Equal(t, tc.want, string(got))
		})
	}
}

func TestSQBackgroundFollowerTurns(t *testing.T) {
	q := newHandlePendingQueue()
	add := func() *stageRequest {
		r := indexedSearch(t, 1, 2, 3)
		r.owner = &SQHandle{background: true, run: &handleExecution{}}
		q.push(r)
		return r
	}
	a, b, c := add(), add(), add()
	// A different primary claimed a later segment. This must not rotate a.
	require.True(t, q.remove(a.entries[1]))
	require.Same(t, a.entries[0], q.peek(true))
	// One physical scan consumes two logical turns.
	require.True(t, q.remove(a.entries[0]))
	require.True(t, q.remove(b.entries[0]))
	for _, e := range []*stageTask{c.entries[0], a.entries[2], b.entries[1], c.entries[1], b.entries[2], c.entries[2]} {
		require.Same(t, e, q.peek(true))
		require.True(t, q.remove(e))
	}
	require.Empty(t, q.nqMergeIndex)
	require.Nil(t, q.peek(true))
}

// Hybrid subqueries share a lane. Finishing a branch must rotate the lane
// if the next branch still has scans, even for single-segment branches.
func TestSQHybridScanTurns(t *testing.T) {
	for _, tc := range []struct {
		name       string
		mergeLater bool
	}{
		{"sequential", false},
		{"laterBranchFollower", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			q := newHandlePendingQueue()
			enqueue := func(h *SQHandle, ids ...int64) *stageRequest {
				r := indexedSearch(t, ids...)
				r.owner = h
				q.push(r)
				return r
			}
			a := &SQHandle{background: true, run: &handleExecution{}}
			b := &SQHandle{background: true, run: &handleExecution{}}
			first := enqueue(a, 1)
			next := enqueue(a, 2, 3)
			other := enqueue(b, 1, 2)
			claim := func(e *stageTask) {
				t.Helper()
				require.Same(t, e, q.peek(true))
				require.True(t, q.remove(e))
			}
			if tc.mergeLater {
				// A merged scan takes a later branch out of FIFO order.
				// The first branch is still pending and keeps its turn.
				require.True(t, q.remove(next.entries[0]))
			}
			claim(first.entries[0])
			claim(other.entries[0])
			claim(next.entries[next.first])
			claim(other.entries[1])
			if !tc.mergeLater {
				claim(next.entries[1])
			}
			require.Nil(t, q.peek(true))
			require.Empty(t, q.nqMergeIndex)
		})
	}
}
