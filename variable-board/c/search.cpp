#include "search.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace {
constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();
constexpr float C_PUCT = 1.1f;
constexpr float NOISE_WEIGHT = 0.25f;
constexpr double OPENING_ALPHA_PER_MOVE = 0.03;

struct Edge {
    float prior;
    uint32_t child;
    uint16_t action;
};

enum class Outcome { Loss = -1, Draw = 0, Win = 1, Unknown = 2 };

struct Proof {
    Outcome outcome = Outcome::Unknown;
    int plies = 0;

    bool known() const { return outcome != Outcome::Unknown; }

    Outcome other_side() const {
        return known() ? static_cast<Outcome>(-static_cast<int>(outcome)) : Outcome::Unknown;
    }

    float value() const { return static_cast<float>(outcome); }
};

struct Node {
    uint32_t first = NONE;
    uint16_t count = 0;
    int visits = 0;
    float weight_sum = 0.0f;
    float value_sum = 0.0f;
    Proof proof;

    float mean() const {
        if (proof.known()) {
            return proof.value();
        }
        return weight_sum > 0 ? value_sum / weight_sum : 0.0f;
    }
};

struct PrefetchEdge {
    uint8_t reservations = 0;
    bool proposed = false;
};

struct PrefetchFrame {
    Board board;
    uint32_t node;
    uint32_t incoming;
};

class Search {
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<uint32_t> path;
    std::mt19937 random;
    Board root{};
    Board leaf{};
    int target = 0;
    bool noise = false;
    std::vector<PrefetchEdge> prefetch_edges;

    static constexpr uint8_t NO_FRONTIER = std::numeric_limits<uint8_t>::max();

    void reserve_prefetch(uint32_t index, uint8_t reservations, std::vector<uint32_t>& touched) {
        PrefetchEdge& edge = prefetch_edges[index];
        if (!edge.reservations) {
            touched.push_back(index);
        }
        edge.reservations = reservations;
    }

    uint32_t select_prefetch(const Node& node) const {
        const float bonus = C_PUCT * std::sqrt(node.weight_sum);
        const float fpu = node.mean();
        float best_score = -std::numeric_limits<float>::infinity();
        uint32_t best_edge = NONE;
        for (uint32_t i = node.first; i < node.first + node.count; ++i) {
            const Edge& edge = edges[i];
            const PrefetchEdge& pending = prefetch_edges[i];
            if (pending.reservations == NO_FRONTIER || child_proof(edge).known()) {
                continue;
            }
            const Node* child = edge.child == NONE ? nullptr : &nodes[edge.child];
            if ((!child || !child->count) && (pending.proposed || pending.reservations)) {
                continue;
            }
            const float q = child && child->visits ? -child->mean() : fpu;
            const float weight = child ? child->weight_sum : 0.0f;
            const float score = q + bonus * edge.prior / (1 + weight + pending.reservations);
            if (score > best_score) {
                best_score = score;
                best_edge = i;
            }
        }
        return best_edge;
    }

    bool propose(Board& board, std::vector<PrefetchFrame>& frames, std::vector<uint32_t>& touched) {
        frames.clear();
        frames.push_back({root, 0, NONE});
        while (!frames.empty()) {
            const PrefetchFrame& frame = frames.back();
            const uint32_t index = select_prefetch(nodes[frame.node]);
            if (index == NONE) {
                if (frame.incoming != NONE) {
                    reserve_prefetch(frame.incoming, NO_FRONTIER, touched);
                }
                frames.pop_back();
                continue;
            }

            const Edge& edge = edges[index];
            Board next = frame.board;
            make_move(&next, edge.action);
            if (edge.child != NONE && nodes[edge.child].count) {
                frames.push_back({next, edge.child, index});
                continue;
            }

            prefetch_edges[index].proposed = true;
            if (next.result != IN_PROGRESS) {
                continue;
            }
            for (const PrefetchFrame& step : frames) {
                if (step.incoming != NONE) {
                    const auto reservations = prefetch_edges[step.incoming].reservations;
                    reserve_prefetch(step.incoming, static_cast<uint8_t>(reservations + 1), touched);
                }
            }
            board = next;
            return true;
        }
        return false;
    }

    Proof solve(const Node& node) const {
        bool all_known = true;
        bool can_draw = false;
        int longest_loss = 0;
        int shortest_win = std::numeric_limits<int>::max();
        for (uint32_t i = node.first; i < node.first + node.count; ++i) {
            const auto child = edges[i].child;
            if (child == NONE || !nodes[child].proof.known()) {
                all_known = false;
                continue;
            }
            const Proof proof = nodes[child].proof;
            if (proof.outcome == Outcome::Loss) {
                shortest_win = std::min(shortest_win, proof.plies + 1);
            } else if (proof.outcome == Outcome::Draw) {
                can_draw = true;
            } else {
                longest_loss = std::max(longest_loss, proof.plies + 1);
            }
        }
        if (shortest_win != std::numeric_limits<int>::max()) {
            return {Outcome::Win, shortest_win};
        }
        if (all_known) {
            return can_draw ? Proof{Outcome::Draw, 0} : Proof{Outcome::Loss, longest_loss};
        }
        return {};
    }

    void backup(float value, Proof terminal = {}, float weight = 1.0f) {
        bool new_proof = false;
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            Node& node = nodes[*it];
            ++node.visits;
            node.weight_sum += weight;
            node.value_sum += value * weight;
            value = -value;
            if (it == path.rbegin()) {
                node.proof = terminal;
            } else if (new_proof) {
                node.proof = solve(node);
            }
            new_proof = node.proof.known();
        }
    }

    Proof child_proof(const Edge& edge) const {
        return edge.child == NONE ? Proof{} : nodes[edge.child].proof;
    }

    bool eligible(const Node& root_node, const Edge& edge) const {
        const Proof child = child_proof(edge);
        if (!root_node.proof.known()) {
            return child.outcome != Outcome::Win;
        }
        return child.other_side() == root_node.proof.outcome
            && (root_node.proof.outcome == Outcome::Draw || child.plies + 1 == root_node.proof.plies);
    }

    uint32_t select(const Node& node) {
        const float bonus = C_PUCT * std::sqrt(node.weight_sum);
        const float fpu = node.mean();
        float best_score = -std::numeric_limits<float>::infinity();
        auto best_edge = node.first;
        for (uint32_t i = node.first; i < node.first + node.count; ++i) {
            const Edge& edge = edges[i];
            if (child_proof(edge).known()) {
                continue;
            }
            const int visits = edge.child == NONE ? 0 : nodes[edge.child].visits;
            const float q = visits ? -nodes[edge.child].mean() : fpu;
            const float weight = edge.child == NONE ? 0.0f : nodes[edge.child].weight_sum;
            const float score = q + bonus * edge.prior / (1 + weight);
            if (score > best_score) {
                best_score = score;
                best_edge = i;
            }
        }
        return best_edge;
    }

    void add_root_noise(const Node& node) {
        if (node.count < 2) {
            return;
        }
        // KataGo shares half the concentration uniformly and shapes the other half by the legal priors.
        double weights[MAX_ACTION_COUNT];
        double log_sum = 0.0;
        for (uint16_t i = 0; i < node.count; ++i) {
            const double prior = edges[node.first + i].prior;
            weights[i] = std::log(std::min(0.01, prior) + 1e-20);
            log_sum += weights[i];
        }
        const double mean = log_sum / node.count;
        double weight_sum = 0.0;
        for (uint16_t i = 0; i < node.count; ++i) {
            weights[i] = std::max(0.0, weights[i] - mean);
            weight_sum += weights[i];
        }

        // Keep total concentration fixed within each game.
        const double total_alpha = OPENING_ALPHA_PER_MOVE * root.squares();
        const double uniform = 1.0 / node.count;
        std::gamma_distribution<double> gamma;
        double sum = 0.0;
        for (uint16_t i = 0; i < node.count; ++i) {
            const double shaped = weight_sum > 0.0 ? weights[i] / weight_sum : uniform;
            const double alpha = total_alpha * 0.5 * (uniform + shaped);
            weights[i] = gamma(random, decltype(gamma)::param_type(alpha, 1.0));
            sum += weights[i];
        }
        if (sum > 0.0) {
            for (uint16_t i = 0; i < node.count; ++i) {
                auto& prior = edges[node.first + i].prior;
                prior = static_cast<float>((1.0 - NOISE_WEIGHT) * prior + NOISE_WEIGHT * weights[i] / sum);
            }
        }
    }

public:
    explicit Search(uint32_t seed) : random(seed) {}

    void seed(uint32_t seed) { random.seed(seed); }

    void start(const Board& board, int simulations, bool use_noise) {
        root = board;
        target = board.result == IN_PROGRESS ? simulations : 0;
        noise = use_noise;
        nodes.clear();
        edges.clear();
        prefetch_edges.clear();
        nodes.emplace_back();
    }

    bool request(Board& board) {
        while (target > 0 && nodes.front().visits < target && !nodes.front().proof.known()) {
            leaf = root;
            uint32_t index = 0;
            path.clear();
            path.push_back(index);
            while (nodes[index].count) {
                Edge& edge = edges[select(nodes[index])];
                if (edge.child == NONE) {
                    edge.child = static_cast<uint32_t>(nodes.size());
                    nodes.emplace_back();
                }
                make_move(&leaf, edge.action);
                index = edge.child;
                path.push_back(index);
            }
            if (leaf.result == IN_PROGRESS) {
                board = leaf;
                return true;
            }
            const Outcome outcome = leaf.result == DRAW ? Outcome::Draw :
                (leaf.result == BLACK_WIN + leaf.current_player ? Outcome::Win : Outcome::Loss);
            const Proof terminal{outcome, 0};
            backup(terminal.value(), terminal);
        }
        return false;
    }

    int prefetch(Board* output, int capacity) {
        capacity = std::min({capacity, target - nodes.front().visits - 1, int{NO_FRONTIER} - 2});
        if (capacity <= 0 || path.size() < 2) {
            return 0;
        }

        // This planner never expands tree nodes or writes to the real PUCT statistics.
        prefetch_edges.resize(edges.size());
        std::vector<uint32_t> touched;
        for (size_t depth = 1; depth < path.size(); ++depth) {
            const Node& parent = nodes[path[depth - 1]];
            for (uint32_t i = parent.first; i < parent.first + parent.count; ++i) {
                if (edges[i].child == path[depth]) {
                    reserve_prefetch(i, 1, touched);
                    break;
                }
            }
        }

        std::vector<PrefetchFrame> frames;
        int count = 0;
        while (count < capacity && propose(output[count], frames, touched)) {
            ++count;
        }
        for (const uint32_t edge : touched) {
            prefetch_edges[edge].reservations = 0;
        }
        return count;
    }

    void feed(const float* logits, float value, float weight) {
        const auto index = path.back();
        Node& node = nodes[index];
        uint8_t mask[MAX_ACTION_COUNT];
        get_legal_moves(&leaf, mask);
        float maximum = -std::numeric_limits<float>::infinity();
        for (int action = 0; action < root.action_count(); ++action) {
            if (mask[action] && std::isfinite(logits[action])) {
                maximum = std::max(maximum, logits[action]);
            }
        }
        node.first = static_cast<uint32_t>(edges.size());
        float sum = 0.0f;
        for (int action = 0; action < root.action_count(); ++action) {
            if (mask[action]) {
                const float prior = std::isfinite(logits[action]) ? std::exp(logits[action] - maximum) : 0.0f;
                edges.push_back({prior, NONE, static_cast<uint16_t>(action)});
                ++node.count;
                sum += prior;
            }
        }
        for (uint32_t i = node.first; i < node.first + node.count; ++i) {
            edges[i].prior = sum > 0.0f ? edges[i].prior / sum : 1.0f / node.count;
        }
        if (index == 0 && noise) {
            add_root_noise(node);
        }
        backup(std::isfinite(value) ? std::clamp(value, -1.0f, 1.0f) : 0.0f, {},
               std::isfinite(weight) ? std::clamp(weight, 0.5f, 2.0f) : 1.0f);
    }

    float root_value() const { return nodes.front().mean(); }

    bool policy(float* output) const {
        if (target == 0 || (!nodes.front().proof.known() && nodes.front().visits < target)) {
            return false;
        }
        const Node& node = nodes.front();
        std::fill_n(output, root.action_count(), 0.0f);
        float max_q = -std::numeric_limits<float>::infinity();
        for (uint32_t i = node.first; i < node.first + node.count; ++i) {
            const Edge& edge = edges[i];
            if (edge.child != NONE && eligible(node, edge)) {
                max_q = std::max(max_q, -nodes[edge.child].mean());
            }
        }
        float sum = 0.0f;
        for (uint32_t i = node.first; i < node.first + node.count; ++i) {
            const Edge& edge = edges[i];
            if (edge.child != NONE && eligible(node, edge)) {
                const Node& child = nodes[edge.child];
                const float visits = static_cast<float>(child.visits);
                const float weight = -child.mean() < max_q - 0.4f ? 0.1f : 1.0f;
                output[edge.action] = visits * weight;
                sum += output[edge.action];
            }
        }
        if (sum == 0.0f) {
            int count = 0;
            for (uint32_t i = node.first; i < node.first + node.count; ++i) {
                const Edge& edge = edges[i];
                if (eligible(node, edge)) {
                    output[edge.action] = edge.prior;
                    sum += edge.prior;
                    ++count;
                }
            }
            if (sum == 0.0f && count > 0) {
                for (uint32_t i = node.first; i < node.first + node.count; ++i) {
                    const Edge& edge = edges[i];
                    if (eligible(node, edge)) {
                        output[edge.action] = 1.0f / count;
                    }
                }
                return true;
            }
        }
        if (sum == 0.0f) {
            return false;
        }
        for (uint32_t i = node.first; i < node.first + node.count; ++i) {
            output[edges[i].action] /= sum;
        }
        return true;
    }

    int root_stats(float* q_values, int* visits) const {
        std::fill_n(q_values, root.action_count(), 0.0f);
        std::fill_n(visits, root.action_count(), 0);
        const Node& root_node = nodes.front();
        for (uint32_t offset = 0; offset < root_node.count; ++offset) {
            const Edge& edge = edges[root_node.first + offset];
            if (edge.child != NONE) {
                visits[edge.action] = nodes[edge.child].visits;
                q_values[edge.action] = -nodes[edge.child].mean();
            }
        }
        return root_node.visits;
    }

    void root_proofs(int* outcomes, int* plies) const {
        std::fill_n(outcomes, root.action_count(), static_cast<int>(Outcome::Unknown));
        std::fill_n(plies, root.action_count(), 0);
        const Node& node = nodes.front();
        for (uint32_t i = node.first; i < node.first + node.count; ++i) {
            const Edge& edge = edges[i];
            const Proof proof = child_proof(edge);
            if (proof.known()) {
                outcomes[edge.action] = static_cast<int>(proof.other_side());
                plies[edge.action] = proof.plies + 1;
            }
        }
    }
};

struct Batch {
    std::vector<Search> searches;
    std::vector<int> pending;
    std::vector<int> slot;

    Batch(int games, uint32_t seed) : slot(games, -1) {
        std::mt19937 random(seed);
        searches.reserve(games);
        pending.reserve(games);
        for (int i = 0; i < games; ++i) {
            searches.emplace_back(random());
        }
    }
};
}

void* mcts_create(int games, uint32_t seed) { return new Batch(games, seed); }
void mcts_destroy(void* batch) { delete static_cast<Batch*>(batch); }

void mcts_seed(void* batch, int game, uint32_t seed) {
    static_cast<Batch*>(batch)->searches[game].seed(seed);
}

void mcts_start(void* batch, int game, const Board* board, int simulations, bool noise) {
    static_cast<Batch*>(batch)->searches[game].start(*board, simulations, noise);
}

int mcts_requests(void* batch, Board* boards) {
    auto& state = *static_cast<Batch*>(batch);
    // Traverse different games in parallel. Keep inference rows in stable game order.
    const int games = static_cast<int>(state.searches.size());
    #pragma omp parallel for if(games >= 16) num_threads(8)
    for (int i = 0; i < games; ++i) {
        state.slot[i] = state.searches[i].request(boards[i]) ? i : -1;
    }
    state.pending.clear();
    for (const int game : state.slot) {
        if (game != -1) {
            boards[state.pending.size()] = boards[game];
            state.pending.push_back(game);
        }
    }
    return static_cast<int>(state.pending.size());
}

int mcts_prefetch_candidates(void* batch, Board* boards, int capacity) {
    auto& state = *static_cast<Batch*>(batch);
    if (state.searches.size() != 1 || state.pending.size() != 1) {
        return 0;
    }
    return state.searches.front().prefetch(boards, capacity);
}

void mcts_feed_weighted(void* batch, const float* logits, const float* values, const float* weights, int action_count) {
    auto& state = *static_cast<Batch*>(batch);
    const int count = static_cast<int>(state.pending.size());
    #pragma omp parallel for if(count >= 16) num_threads(8)
    for (int i = 0; i < count; ++i) {
        state.searches[state.pending[i]].feed(logits + i * action_count, values[i], weights[i]);
    }
    state.pending.clear();
}

float mcts_root_value(void* batch, int game) {
    return static_cast<Batch*>(batch)->searches[game].root_value();
}

bool mcts_policy(void* batch, int game, float* policy) {
    return static_cast<Batch*>(batch)->searches[game].policy(policy);
}

int mcts_root_stats(void* batch, int game, float* q_values, int* visits) {
    return static_cast<Batch*>(batch)->searches[game].root_stats(q_values, visits);
}

void mcts_root_proofs(void* batch, int game, int* outcomes, int* plies) {
    static_cast<Batch*>(batch)->searches[game].root_proofs(outcomes, plies);
}
