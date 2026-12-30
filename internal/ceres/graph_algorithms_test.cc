// Ceres Solver - A fast non-linear least squares minimizer
// Copyright 2023 Google Inc. All rights reserved.
// http://ceres-solver.org/
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// * Neither the name of Google Inc. nor the names of its contributors may be
//   used to endorse or promote products derived from this software without
//   specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Author: sameeragarwal@google.com (Sameer Agarwal)

#include "ceres/graph_algorithms.h"

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <ostream>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/str_format.h"
#include "ceres/graph.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace ceres::internal {

template <typename Vertex>
void PrintTo(const IndependentSetPartition<Vertex>& partition,
             std::ostream* os) {
  *os << "{independent_set: "
      << ::testing::PrintToString(partition.independent_set)
      << ", complement: " << ::testing::PrintToString(partition.complement)
      << "}";
}

namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::ExplainMatchResult;
using ::testing::IsEmpty;
using ::testing::StringMatchResultListener;
using ::testing::UnorderedElementsAre;
using ::testing::Values;

Graph<int> MakeGraph(int num_vertices,
                     std::initializer_list<std::pair<int, int>> edges) {
  Graph<int> graph;
  for (int i = 0; i < num_vertices; ++i) {
    graph.AddVertex(i);
  }
  for (const auto& [u, v] : edges) {
    graph.AddEdge(u, v);
  }
  return graph;
}

MATCHER_P2(PartitionIs, independent_set_matcher, complement_matcher, "") {
  bool ok = true;
  StringMatchResultListener independent_listener;
  if (!ExplainMatchResult(independent_set_matcher,
                          arg.independent_set,
                          &independent_listener)) {
    *result_listener << "independent_set " << independent_listener.str();
    ok = false;
  }
  StringMatchResultListener complement_listener;
  if (!ExplainMatchResult(
          complement_matcher, arg.complement, &complement_listener)) {
    if (!ok) {
      *result_listener << "; ";
    }
    *result_listener << "complement " << complement_listener.str();
    ok = false;
  }
  return ok;
}

// Verifies every clause of IndependentSetOrdering's contract:
// 1. independent_set and complement partition graph.vertices().
// 2. independent_set contains no adjacent vertices.
// 3. independent_set is maximal (every vertex in complement has a neighbor in
//    independent_set).
// 4. Both independent_set and complement are ordered by non-decreasing degree,
//    with equal-degree ties preserving relative order in vertex_order.
MATCHER_P2(IsMaximalIndependentSetPartitionOf, graph, vertex_order, "") {
  using Vertex =
      typename std::decay_t<decltype(arg.independent_set)>::value_type;

  const std::size_t total_size =
      arg.independent_set.size() + arg.complement.size();
  if (total_size != graph.vertices().size()) {
    *result_listener << "partition has " << total_size << " vertices, expected "
                     << graph.vertices().size();
    return false;
  }

  absl::flat_hash_map<Vertex, int> input_position;
  input_position.reserve(vertex_order.size());
  for (int i = 0; i < static_cast<int>(vertex_order.size()); ++i) {
    input_position.emplace(vertex_order[i], i);
  }

  absl::flat_hash_set<Vertex> independent_vertices;
  for (const Vertex& v : arg.independent_set) {
    if (!graph.vertices().contains(v)) {
      *result_listener << "independent_set contains unknown vertex "
                       << ::testing::PrintToString(v);
      return false;
    }
    if (!independent_vertices.insert(v).second) {
      *result_listener << "independent_set contains duplicate vertex "
                       << ::testing::PrintToString(v);
      return false;
    }
  }

  absl::flat_hash_set<Vertex> all_vertices = independent_vertices;
  for (const Vertex& v : arg.complement) {
    if (!graph.vertices().contains(v)) {
      *result_listener << "complement contains unknown vertex "
                       << ::testing::PrintToString(v);
      return false;
    }
    if (!all_vertices.insert(v).second) {
      *result_listener << "complement contains duplicate vertex "
                       << ::testing::PrintToString(v);
      return false;
    }
  }

  for (const Vertex& v : arg.independent_set) {
    for (const Vertex& neighbor : graph.Neighbors(v)) {
      if (independent_vertices.contains(neighbor)) {
        *result_listener << "independent_set contains adjacent vertices ("
                         << ::testing::PrintToString(v) << ", "
                         << ::testing::PrintToString(neighbor) << ")";
        return false;
      }
    }
  }

  for (const Vertex& v : arg.complement) {
    bool has_independent_neighbor = false;
    for (const Vertex& neighbor : graph.Neighbors(v)) {
      if (independent_vertices.contains(neighbor)) {
        has_independent_neighbor = true;
        break;
      }
    }
    if (!has_independent_neighbor) {
      *result_listener << "complement vertex " << ::testing::PrintToString(v)
                       << " has no neighbor in independent_set (not maximal)";
      return false;
    }
  }

  auto check_order = [&](const char* name, const std::vector<Vertex>& list) {
    for (std::size_t i = 1; i < list.size(); ++i) {
      const std::size_t prev_deg = graph.Neighbors(list[i - 1]).size();
      const std::size_t curr_deg = graph.Neighbors(list[i]).size();
      if (prev_deg > curr_deg) {
        *result_listener << name << " is not sorted by degree at index " << i
                         << ": deg(" << ::testing::PrintToString(list[i - 1])
                         << ")=" << prev_deg << " > deg("
                         << ::testing::PrintToString(list[i])
                         << ")=" << curr_deg;
        return false;
      }
      if (prev_deg == curr_deg &&
          input_position.at(list[i - 1]) >= input_position.at(list[i])) {
        *result_listener << name << " broke equal-degree tie out of order for ("
                         << ::testing::PrintToString(list[i - 1]) << ", "
                         << ::testing::PrintToString(list[i]) << ")";
        return false;
      }
    }
    return true;
  };

  return check_order("independent_set", arg.independent_set) &&
         check_order("complement", arg.complement);
}

// Hashable vertex type without operator< to confirm IndependentSetOrdering
// never relies on Vertex ordering.
struct HashableOnlyVertex {
  int id;

  bool operator==(const HashableOnlyVertex& other) const {
    return id == other.id;
  }

  template <typename H>
  friend H AbslHashValue(H h, const HashableOnlyVertex& v) {
    return H::combine(std::move(h), v.id);
  }

  friend std::ostream& operator<<(std::ostream& os,
                                  const HashableOnlyVertex& v) {
    return os << v.id;
  }
};

TEST(IndependentSetOrderingTest, EmptyGraph) {
  const Graph<int> empty_graph;
  EXPECT_THAT(IndependentSetOrdering(empty_graph, {}),
              PartitionIs(IsEmpty(), IsEmpty()));
}

TEST(IndependentSetOrderingTest, SingleVertex) {
  Graph<int> singleton;
  singleton.AddVertex(42);
  EXPECT_THAT(IndependentSetOrdering(singleton, {42}),
              PartitionIs(ElementsAre(42), IsEmpty()));
}

TEST(IndependentSetOrderingTest, EdgelessGraphPreservesInputOrder) {
  const Graph<int> graph = MakeGraph(5, {});
  EXPECT_THAT(IndependentSetOrdering(graph, {4, 1, 3, 0, 2}),
              PartitionIs(ElementsAre(4, 1, 3, 0, 2), IsEmpty()));
}

TEST(IndependentSetOrderingTest, ChainForwardOrder) {
  // 0-1-2-3-4: vertices 0 and 4 have degree 1; vertices 1, 2, 3 have degree 2.
  const Graph<int> graph = MakeGraph(5, {{0, 1}, {1, 2}, {2, 3}, {3, 4}});
  EXPECT_THAT(IndependentSetOrdering(graph, {0, 1, 2, 3, 4}),
              PartitionIs(ElementsAre(0, 4, 2), ElementsAre(1, 3)));
}

TEST(IndependentSetOrderingTest, ChainReverseOrder) {
  const Graph<int> graph = MakeGraph(5, {{0, 1}, {1, 2}, {2, 3}, {3, 4}});
  EXPECT_THAT(IndependentSetOrdering(graph, {4, 3, 2, 1, 0}),
              PartitionIs(ElementsAre(4, 0, 2), ElementsAre(3, 1)));
}

TEST(IndependentSetOrderingTest, Star) {
  // Leaves have degree 1 (preserving input order); center has degree 4.
  const Graph<int> graph = MakeGraph(5, {{0, 1}, {0, 2}, {0, 3}, {0, 4}});
  EXPECT_THAT(IndependentSetOrdering(graph, {0, 3, 1, 4, 2}),
              PartitionIs(ElementsAre(3, 1, 4, 2), ElementsAre(0)));
}

TEST(IndependentSetOrderingTest, CompleteGraphBreaksTiesAscending) {
  const Graph<int> graph =
      MakeGraph(4, {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}});
  EXPECT_THAT(IndependentSetOrdering(graph, {0, 1, 2, 3}),
              PartitionIs(ElementsAre(0), ElementsAre(1, 2, 3)));
}

TEST(IndependentSetOrderingTest, CompleteGraphBreaksTiesShuffled) {
  const Graph<int> graph =
      MakeGraph(4, {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}});
  EXPECT_THAT(IndependentSetOrdering(graph, {2, 0, 3, 1}),
              PartitionIs(ElementsAre(2), ElementsAre(0, 3, 1)));
}

TEST(IndependentSetOrderingTest, MixedDegreesAndComplementOrder) {
  // Disconnected graph exercising distinct degrees and equal-degree ties in
  // both independent_set and complement:
  // - Isolated vertex: 9 (deg 0)
  // - Single edge: 0 - 1 (both deg 1)
  // - Triangle: 2 - 3 - 4 - 2 (all deg 2)
  // - Star with center 5 (deg 3) and leaves 6, 7, 8 (deg 1)
  const Graph<int> graph =
      MakeGraph(10, {{0, 1}, {2, 3}, {3, 4}, {4, 2}, {5, 6}, {5, 7}, {5, 8}});

  // Degree 0: 9 -> S
  // Degree 1 in input order: 8, 1, 6, 0, 7 -> S gets {8, 1, 6, 7}, C gets {0}
  // Degree 2 in input order: 4, 3, 2 -> S gets {4}, C gets {3, 2}
  // Degree 3: 5 -> C gets {5}
  EXPECT_THAT(
      IndependentSetOrdering(graph, {5, 4, 3, 2, 8, 1, 6, 0, 7, 9}),
      PartitionIs(ElementsAre(9, 8, 1, 6, 7, 4), ElementsAre(0, 3, 2, 5)));
}

TEST(IndependentSetOrderingTest, HashableOnlyVertexWithoutLessThan) {
  Graph<HashableOnlyVertex> graph;
  const HashableOnlyVertex a{0};
  const HashableOnlyVertex b{1};
  const HashableOnlyVertex c{2};
  graph.AddVertex(a);
  graph.AddVertex(b);
  graph.AddVertex(c);
  graph.AddEdge(a, b);
  graph.AddEdge(b, c);

  EXPECT_THAT(IndependentSetOrdering(graph, {c, b, a}),
              PartitionIs(ElementsAre(c, a), ElementsAre(b)));
}

class IndependentSetOrderingRandomGraphTest
    : public ::testing::TestWithParam<double> {};

TEST_P(IndependentSetOrderingRandomGraphTest,
       SatisfiesContractAndIsDeterministic) {
  const double density = GetParam();
  std::mt19937 prng(12345 + static_cast<unsigned>(density * 1000));
  std::bernoulli_distribution edge_dist(density);

  for (int trial = 0; trial < 10; ++trial) {
    SCOPED_TRACE(absl::StrFormat("density=%.1f, trial=%d", density, trial));
    const int num_vertices = 1 + (trial * 3);
    Graph<int> graph;
    Graph<int> reversed_graph;
    for (int i = 0; i < num_vertices; ++i) {
      graph.AddVertex(i);
      reversed_graph.AddVertex(num_vertices - 1 - i);
    }
    std::vector<std::pair<int, int>> edges;
    for (int i = 0; i < num_vertices; ++i) {
      for (int j = i + 1; j < num_vertices; ++j) {
        if (edge_dist(prng)) {
          graph.AddEdge(i, j);
          edges.emplace_back(i, j);
        }
      }
    }
    for (auto it = edges.rbegin(); it != edges.rend(); ++it) {
      reversed_graph.AddEdge(it->second, it->first);
    }

    std::vector<int> order(num_vertices);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), prng);

    const IndependentSetPartition<int> first =
        IndependentSetOrdering(graph, order);
    const IndependentSetPartition<int> second =
        IndependentSetOrdering(reversed_graph, order);

    EXPECT_THAT(first, IsMaximalIndependentSetPartitionOf(graph, order));
    EXPECT_THAT(second,
                PartitionIs(ElementsAreArray(first.independent_set),
                            ElementsAreArray(first.complement)));
  }
}

INSTANTIATE_TEST_SUITE_P(Densities,
                         IndependentSetOrderingRandomGraphTest,
                         Values(0.0, 0.1, 0.3, 0.6, 1.0),
                         [](const ::testing::TestParamInfo<double>& info) {
                           return absl::StrFormat(
                               "Density%03d",
                               static_cast<int>(info.param * 100));
                         });

class IndependentSetOrderingDeathTest : public ::testing::Test {
 protected:
  void SetUp() final { graph_ = MakeGraph(3, {{0, 1}, {1, 2}}); }

  Graph<int> graph_;
};

TEST_F(IndependentSetOrderingDeathTest, RejectsTooShortVertexOrder) {
  EXPECT_DEATH_IF_SUPPORTED(IndependentSetOrdering(graph_, {0, 1}),
                            "vertex_order.size\\(\\) == num_vertices");
}

TEST_F(IndependentSetOrderingDeathTest, RejectsTooLongVertexOrder) {
  EXPECT_DEATH_IF_SUPPORTED(IndependentSetOrdering(graph_, {0, 1, 2, 0}),
                            "vertex_order.size\\(\\) == num_vertices");
}

TEST_F(IndependentSetOrderingDeathTest, RejectsDuplicateVertex) {
  // Duplicate vertex that lands in complement (would slip past a naive
  // output-size check if duplicates were not checked up front).
  EXPECT_DEATH_IF_SUPPORTED(IndependentSetOrdering(graph_, {0, 1, 1}),
                            "duplicate");
}

TEST_F(IndependentSetOrderingDeathTest, RejectsUnknownVertex) {
  EXPECT_DEATH_IF_SUPPORTED(IndependentSetOrdering(graph_, {0, 1, 99}),
                            "not in graph");
}

TEST_F(IndependentSetOrderingDeathTest, RejectsSelfLoop) {
  graph_.AddEdge(0, 0);
  EXPECT_DEATH_IF_SUPPORTED(IndependentSetOrdering(graph_, {0, 1, 2}),
                            "Self-loops");
}

TEST(Degree2MaximumSpanningForest, PreserveWeights) {
  WeightedGraph<int> graph;
  graph.AddVertex(0, 1.0);
  graph.AddVertex(1, 2.0);
  graph.AddEdge(0, 1, 0.5);
  graph.AddEdge(1, 0, 0.5);

  std::unique_ptr<WeightedGraph<int>> forest(
      Degree2MaximumSpanningForest(graph));

  const absl::flat_hash_set<int>& vertices = forest->vertices();
  EXPECT_THAT(vertices, UnorderedElementsAre(0, 1));
  EXPECT_EQ(forest->VertexWeight(0), 1.0);
  EXPECT_EQ(forest->VertexWeight(1), 2.0);
  EXPECT_THAT(forest->Neighbors(0), UnorderedElementsAre(1));
  EXPECT_EQ(forest->EdgeWeight(0, 1), 0.5);
}

TEST(Degree2MaximumSpanningForest, StarGraph) {
  WeightedGraph<int> graph;
  graph.AddVertex(0);
  graph.AddVertex(1);
  graph.AddVertex(2);
  graph.AddVertex(3);
  graph.AddVertex(4);

  graph.AddEdge(0, 1, 1.0);
  graph.AddEdge(0, 2, 2.0);
  graph.AddEdge(0, 3, 3.0);
  graph.AddEdge(0, 4, 4.0);

  std::unique_ptr<WeightedGraph<int>> forest(
      Degree2MaximumSpanningForest(graph));
  const absl::flat_hash_set<int>& vertices = forest->vertices();
  EXPECT_THAT(vertices, UnorderedElementsAre(0, 1, 2, 3, 4));
  EXPECT_THAT(forest->Neighbors(0), UnorderedElementsAre(4, 3));
  EXPECT_THAT(forest->Neighbors(3), UnorderedElementsAre(0));
  EXPECT_THAT(forest->Neighbors(4), UnorderedElementsAre(0));
  EXPECT_THAT(forest->Neighbors(1), IsEmpty());
  EXPECT_THAT(forest->Neighbors(2), IsEmpty());
}

}  // namespace
}  // namespace ceres::internal
