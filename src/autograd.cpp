#include <cmath>
#include <unordered_map>
#include <utility>

#include "vktrain/vktrain.h"

namespace vt {
namespace {

NodePtr make_node(Context& c, Tensor value, std::vector<NodePtr> inputs, const char* name) {
    auto n = std::make_shared<Node>();
    n->ctx = &c;
    n->value = std::move(value);
    n->inputs = std::move(inputs);
    n->name = name ? name : "";
    return n;
}

// dst.grad += g
void accum(Context& c, Node& dst, const Tensor& g) {
    if (!dst.grad.s) {
        dst.grad = c.alloc(dst.value.shape, dst.value.dtype);
        dst.grad_ready = false;
    }
    if (!dst.grad_ready) {
        c.copy(dst.grad, g);
        dst.grad_ready = true;
    } else {
        c.add_inplace(dst.grad, g);
    }
}

// dst.grad (+)= A * B
void accum_mm(Context& c, Node& dst, const Tensor& a, const Tensor& b, bool ta, bool tb) {
    if (!dst.grad.s) {
        dst.grad = c.alloc(dst.value.shape, dst.value.dtype);
        dst.grad_ready = false;
    }
    c.matmul(a, b, dst.grad, ta, tb, dst.grad_ready);
    dst.grad_ready = true;
}

}  // namespace

Tensor reshape(const Tensor& t, Shape s) {
    VT_CHECK(t.numel() == s.numel(), "reshape: element count mismatch");
    Tensor r = t;
    r.shape = std::move(s);
    return r;
}

NodePtr make_input(Context& c, Tensor t, const char* name) {
    return make_node(c, std::move(t), {}, name);
}

NodePtr make_param(Context& c, Shape s, const char* name) {
    return make_param(c, std::move(s), DType::F32, name);
}

NodePtr make_param(Context& c, Shape s, DType dt, const char* name) {
    // Zero-fill through the backend so the write is ordered before any use.
    Tensor t = c.zeros(s, dt);
    return make_node(c, std::move(t), {}, name);
}

NodePtr mm(Context& c, NodePtr a, NodePtr b) {
    Shape cs{a->value.shape[0], b->value.shape[1]};
    Tensor out = c.alloc(cs, a->value.dtype);
    c.matmul(a->value, b->value, out, false, false, false);
    auto n = make_node(c, out, {a, b}, "matmul");
    Node* self = n.get();  // raw pointer: capturing the shared_ptr would cycle
    n->bwd = [&c, a, b, self]() {
        // dA = dC * B^T: tb reads B[n*ldb + k], i.e. B[k_in, n_out].
        accum_mm(c, *a, self->grad, b->value, false, true);
        // dB = A^T * dC
        accum_mm(c, *b, a->value, self->grad, true, false);
    };
    return n;
}

NodePtr linear(Context& c, NodePtr x, NodePtr w, NodePtr b) {
    NodePtr y = mm(c, x, w);
    Tensor out = c.alloc(y->value.shape, y->value.dtype);
    c.bias_add(y->value, b->value, out);
    auto n = make_node(c, out, {y, b}, "bias_add");
    Node* self = n.get();
    n->bwd = [&c, y, b, self]() {
        accum(c, *y, self->grad);
        if (!b->grad.s || !b->grad_ready) {
            if (!b->grad.s) b->grad = c.alloc(b->value.shape, b->value.dtype);
            c.fill(b->grad, 0.f);
            b->grad_ready = true;
        }
        c.bias_grad(self->grad, b->grad);
    };
    return n;
}

NodePtr relu(Context& c, NodePtr x) {
    Tensor out = c.alloc(x->value.shape, x->value.dtype);
    c.relu_fwd(x->value, out);
    auto n = make_node(c, out, {x}, "relu");
    Node* self = n.get();
    n->bwd = [&c, x, self]() {
        if (!x->grad.s) {
            x->grad = c.alloc(x->value.shape, x->value.dtype);
            x->grad_ready = false;
        }
        c.relu_bwd(x->value, self->grad, x->grad, x->grad_ready);
        x->grad_ready = true;
    };
    return n;
}

NodePtr gelu(Context& c, NodePtr x) {
    Tensor out = c.alloc(x->value.shape, x->value.dtype);
    c.gelu_fwd(x->value, out);
    auto n = make_node(c, out, {x}, "gelu");
    Node* self = n.get();
    n->bwd = [&c, x, self]() {
        if (!x->grad.s) {
            x->grad = c.alloc(x->value.shape, x->value.dtype);
            x->grad_ready = false;
        }
        c.gelu_bwd(x->value, self->grad, x->grad, x->grad_ready);
        x->grad_ready = true;
    };
    return n;
}

NodePtr cross_entropy(Context& c, NodePtr logits, Tensor targets) {
    const int batch = static_cast<int>(logits->value.shape[0]);
    Tensor loss = c.alloc({1}, DType::F32);
    Tensor rowloss = c.alloc({batch}, DType::F32);
    Tensor dlogits = c.alloc(logits->value.shape, DType::F32);
    c.fill(loss, 0.f);
    c.softmax_ce(logits->value, targets, rowloss, loss, dlogits, batch,
                 1.0f / static_cast<float>(batch));
    c.keep(rowloss);
    auto n = make_node(c, loss, {logits}, "cross_entropy");
    n->bwd = [&c, logits, dlogits]() { accum(c, *logits, dlogits); };
    return n;
}

NodePtr cast(Context& c, NodePtr x, DType dt) {
    if (x->value.dtype == dt) return x;
    Tensor out = c.alloc(x->value.shape, dt);
    c.cast(out, x->value);
    auto n = make_node(c, out, {x}, "cast");
    Node* self = n.get();
    n->bwd = [&c, x, self, dt]() {
        Tensor tmp = c.alloc(x->value.shape, x->value.dtype);
        c.cast(tmp, self->grad);
        accum(c, *x, tmp);
        c.keep(tmp);
    };
    return n;
}

NodePtr attention(Context& c, NodePtr q, NodePtr k, NodePtr v, float scale, bool causal) {
    VT_CHECK(q && k && v, "attention: null input");
    VT_CHECK(q->value.shape.rank() == 4 && k->value.shape.rank() == 4 &&
                 v->value.shape.rank() == 4,
             "attention: inputs must be [B,H,T,D]");
    VT_CHECK(q->value.dtype == k->value.dtype && k->value.dtype == v->value.dtype,
             "attention: dtype mismatch");
    const i64 D = q->value.shape[3];
    const i64 BH = q->value.shape[0] * q->value.shape[1];
    const i64 T = q->value.shape[2];
    if (scale == 0.f) scale = 1.0f / std::sqrt(static_cast<float>(D));

    Tensor out = c.alloc(q->value.shape, q->value.dtype);
    Tensor lse = c.alloc({BH * T}, DType::F32);
    c.attention_fwd(q->value, k->value, v->value, out, lse, scale, causal);

    auto n = make_node(c, out, {q, k, v}, "attention");
    Node* self = n.get();
    n->bwd = [&c, q, k, v, self, lse, scale, causal]() {
        Tensor dq = c.alloc(q->value.shape, q->value.dtype);
        Tensor dk = c.alloc(k->value.shape, k->value.dtype);
        Tensor dv = c.alloc(v->value.shape, v->value.dtype);
        c.attention_bwd(q->value, k->value, v->value, self->value, self->grad, lse, dq, dk, dv,
                        scale, causal);
        accum(c, *q, dq);
        accum(c, *k, dk);
        accum(c, *v, dv);
        c.keep(dq);
        c.keep(dk);
        c.keep(dv);
    };
    return n;
}

NodePtr add(Context& c, NodePtr a, NodePtr b) {
    VT_CHECK(a->value.numel() == b->value.numel(), "add: size mismatch");
    Tensor out = c.alloc(a->value.shape, a->value.dtype);
    c.copy(out, a->value);
    c.add_inplace(out, b->value);
    auto n = make_node(c, out, {a, b}, "add");
    Node* self = n.get();
    n->bwd = [&c, a, b, self]() {
        accum(c, *a, self->grad);
        accum(c, *b, self->grad);
    };
    return n;
}

NodePtr transpose_bthd(Context& c, NodePtr x, bool to_bhtd, Shape outShape) {
    Tensor out = c.alloc(outShape, x->value.dtype);
    c.transpose_bthd(x->value, out, to_bhtd);
    auto n = make_node(c, out, {x}, "transpose_bthd");
    Node* self = n.get();
    n->bwd = [&c, x, self, to_bhtd]() {
        Tensor tmp = c.alloc(x->value.shape, x->value.dtype);
        c.transpose_bthd(self->grad, tmp, !to_bhtd);
        accum(c, *x, tmp);
        c.keep(tmp);
    };
    return n;
}

NodePtr layernorm(Context& c, NodePtr x, NodePtr gamma, NodePtr beta, float eps) {
    const i64 N = x->value.shape[x->value.shape.rank() - 1];
    const i64 rows = x->value.numel() / N;
    Tensor y = c.alloc(x->value.shape, x->value.dtype);
    Tensor mean = c.alloc({rows}, DType::F32);
    Tensor rstd = c.alloc({rows}, DType::F32);
    c.layernorm_fwd(x->value, gamma->value, beta->value, y, mean, rstd, eps);

    auto n = make_node(c, y, {x, gamma, beta}, "layernorm");
    Node* self = n.get();
    n->bwd = [&c, x, gamma, beta, self, mean, rstd]() {
        Tensor dx = c.alloc(x->value.shape, x->value.dtype);
        c.layernorm_bwd(x->value, self->grad, gamma->value, mean, rstd, dx);
        accum(c, *x, dx);
        c.keep(dx);

        Tensor dg = c.alloc(gamma->value.shape, gamma->value.dtype);
        Tensor db = c.alloc(beta->value.shape, beta->value.dtype);
        c.fill(dg, 0.f);
        c.fill(db, 0.f);
        c.layernorm_bwd_params(x->value, self->grad, gamma->value, mean, rstd, dg, db);
        accum(c, *gamma, dg);
        accum(c, *beta, db);
        c.keep(dg);
        c.keep(db);
    };
    return n;
}

NodePtr reshape(Context& c, NodePtr x, Shape s) {
    VT_CHECK(x->value.numel() == s.numel(), "reshape: element count mismatch");
    Tensor v = reshape(x->value, s);
    auto n = make_node(c, v, {x}, "reshape");
    Node* self = n.get();
    n->bwd = [&c, x, self]() {
        Tensor g = self->grad;
        g.shape = x->value.shape;
        accum(c, *x, g);
        c.keep(g);
    };
    return n;
}

void backward(NodePtr loss) {
    VT_CHECK(loss && loss->ctx, "backward: invalid loss node");
    Context& c = *loss->ctx;

    if (!loss->grad.s) loss->grad = c.alloc(loss->value.shape);
    c.fill(loss->grad, 1.0f);
    loss->grad_ready = true;

    // Iterative post-order DFS: children are emitted before their parents.
    std::vector<Node*> order;
    std::unordered_map<Node*, int> state;
    std::vector<std::pair<Node*, size_t>> stack;
    stack.emplace_back(loss.get(), 0);
    state[loss.get()] = 1;
    while (!stack.empty()) {
        Node* n = stack.back().first;
        size_t& idx = stack.back().second;
        if (idx < n->inputs.size()) {
            Node* child = n->inputs[idx].get();
            ++idx;
            if (state.find(child) == state.end()) {
                state[child] = 1;
                stack.emplace_back(child, 0);
            }
        } else {
            order.push_back(n);
            stack.pop_back();
        }
    }

    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        Node* n = *it;
        if (n->bwd && n->grad.s) n->bwd();
    }
}

void zero_grads(const std::vector<NodePtr>& params) {
    for (const auto& p : params) {
        if (!p || !p->ctx) continue;
        if (!p->grad.s) p->grad = p->ctx->alloc(p->value.shape, p->value.dtype);
        p->ctx->fill(p->grad, 0.f);
        p->grad_ready = true;
    }
}

}  // namespace vt
