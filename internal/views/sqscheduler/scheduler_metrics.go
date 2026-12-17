package sqscheduler

import (
	"context"
	"time"

	"github.com/cockroachdb/errors"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/milvus-io/milvus/internal/views/viewerror"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func (h *SQHandle) class() string {
	if h.background {
		return "background"
	}
	return "foreground"
}

func (h *SQHandle) observeResult(outcome string) {
	s := h.scheduler
	s.metrics.ClassRequests.WithLabelValues(s.nodeLabel(), h.class(), outcome).Inc()
}

func (s *SQScheduler) observeDepth() {
	s.metrics.PendingTasks.WithLabelValues(s.nodeLabel()).Set(float64(s.queue.len()))
}

func (s *SQScheduler) observeHandles() {
	s.metrics.OpenHandles.WithLabelValues(s.nodeLabel()).Set(float64(len(s.handles)))
}

func (s *SQScheduler) observeActive() {
	s.metrics.ActiveSlots.WithLabelValues(s.nodeLabel()).Set(float64(s.slots.active))
}

func (s *SQScheduler) observeExit(r *stageRequest, count int, outcome string) {
	if count == 0 {
		return
	}
	wait := time.Since(r.enqueued)
	r.observation.QueueDuration += time.Duration(count) * wait
	if r.maxWait == 0 {
		trace.SpanFromContext(r.ctx).AddEvent("QueryView first segment queue exit", trace.WithAttributes(attribute.Float64("wait_ms", float64(wait)/float64(time.Millisecond)), attribute.String("outcome", outcome)))
	}
	r.maxWait = wait
	if outcome == "dispatched" {
		s.metrics.ClassQueueWait.WithLabelValues(s.nodeLabel(), r.owner.class()).Observe(float64(wait) / float64(time.Millisecond))
	}
	h := s.metrics.TaskQueueWait.WithLabelValues(s.nodeLabel(), r.op, outcome)
	for range count {
		h.Observe(float64(wait) / float64(time.Millisecond))
	}
}

func (s *SQScheduler) observeCompletion(r *stageRequest) {
	s.metrics.StageQueueWait.WithLabelValues(s.nodeLabel(), r.op).Observe(float64(r.maxWait) / float64(time.Millisecond))
}

func (s *SQScheduler) observeExecution(r *stageRequest, elapsed time.Duration) {
	ms := float64(elapsed) / float64(time.Millisecond)
	s.metrics.TaskExecution.WithLabelValues(s.nodeLabel(), r.op).Observe(ms)
	s.metrics.ClassExecution.WithLabelValues(s.nodeLabel(), r.owner.class()).Observe(ms)
}

func queueOutcome(err error) string {
	switch {
	case viewerror.AsViewError(err).IsOnShutdown():
		return "shutdown"
	case errors.Is(err, context.Canceled):
		return "canceled"
	case errors.Is(err, context.DeadlineExceeded):
		return "deadline"
	case errors.Is(err, merr.ErrServiceTooManyRequests):
		return "budget_exhausted"
	default:
		return "failed"
	}
}
