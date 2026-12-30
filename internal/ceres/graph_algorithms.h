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
//
// Various algorithms that operate on undirected graphs.

#ifndef CERES_INTERNAL_GRAPH_ALGORITHMS_H_
#define CERES_INTERNAL_GRAPH_ALGORITHMS_H_

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "ceres/graph.h"

namespace ceres::internal {

template <typename Vertex>
struct IndependentSetPartition {
  std::vector<Vertex> independent_set;
  std::vector<Vertex> complement;
};

// Partition the vertices of a simple undirected graph G(V, E) (no self-loops)
// into a maximal independent set S and its complement V - S. The maximum
// independent set problem is NP-Hard; this greedy algorithm explores vertices
// in order of increasing degree (the same strategy used by Saad & Li, "MIQR: A
// multilevel incomplete QR preconditioner for large sparse least-squares
// problems", SIMAX, 2007).
//
// Preconditions:
// - G contains no self-loops.
// - vertex_order contains every vertex of G exactly once (a permutation of
//   graph.vertices()).
//
// Equal-degree ties are broken by the order in which vertices appear in
// vertex_order, avoiding non-determinism from hash iteration or
// pointer-address comparisons. Both independent_set (S) and complement (V - S)
// are returned in non-decreasing order of vertex degree, with equal-degree
// ties preserving their relative order in vertex_order.
template <typename Vertex>
IndependentSetPartition<Vertex> IndependentSetOrdering(
    const Graph<Vertex>& graph, const std::vector<Vertex>& vertex_order) {
  const absl::flat_hash_set<Vertex>& vertices = graph.vertices();
  const std::size_t num_vertices = vertices.size();
  CHECK_EQ(vertex_order.size(), num_vertices)
      << "Congratulations, you found a bug in Ceres. Please report it.";

  // Verify vertex_order is a duplicate-free permutation of graph.vertices(),
  // initialize the exclusion map, and cache degrees once to avoid O(V log V)
  // hash lookups during sorting.
  struct VertexWithDegree {
    std::size_t degree;
    Vertex vertex;
  };
  absl::flat_hash_map<Vertex, bool> excluded;
  excluded.reserve(num_vertices);
  std::vector<VertexWithDegree> ordered_vertices;
  ordered_vertices.reserve(num_vertices);
  for (const Vertex& vertex : vertex_order) {
    CHECK(vertices.contains(vertex))
        << "vertex_order contains a vertex not in graph. "
        << "Congratulations, you found a bug in Ceres. Please report it.";
    CHECK(excluded.emplace(vertex, false).second)
        << "vertex_order contains duplicate vertices. "
        << "Congratulations, you found a bug in Ceres. Please report it.";
    ordered_vertices.push_back({graph.Neighbors(vertex).size(), vertex});
  }

  // Compare only by degree so stable_sort preserves vertex_order on ties and
  // does not require Vertex::operator<.
  absl::c_stable_sort(ordered_vertices,
                      [](const VertexWithDegree& a, const VertexWithDegree& b) {
                        return a.degree < b.degree;
                      });

  // Walk vertices in sorted order: include each non-excluded vertex and mark
  // its neighbors excluded; excluded vertices go directly into complement.
  IndependentSetPartition<Vertex> result;
  for (const VertexWithDegree& entry : ordered_vertices) {
    if (excluded[entry.vertex]) {
      result.complement.push_back(entry.vertex);
      continue;
    }

    result.independent_set.push_back(entry.vertex);
    for (const Vertex& neighbor : graph.Neighbors(entry.vertex)) {
      CHECK(!(neighbor == entry.vertex))
          << "Self-loops are not supported. "
          << "Congratulations, you found a bug in Ceres. Please report it.";
      excluded[neighbor] = true;
    }
  }

  return result;
}

// Find the connected component for a vertex implemented using the
// find and update operation for disjoint-set. Recursively traverse
// the disjoint set structure till you reach a vertex whose connected
// component has the same id as the vertex itself. Along the way
// update the connected components of all the vertices. This updating
// is what gives this data structure its efficiency.
template <typename Vertex>
Vertex FindConnectedComponent(const Vertex& vertex,
                              absl::flat_hash_map<Vertex, Vertex>* union_find) {
  auto it = union_find->find(vertex);
  DCHECK(it != union_find->end());
  if (it->second != vertex) {
    it->second = FindConnectedComponent(it->second, union_find);
  }

  return it->second;
}

// Compute a degree two constrained Maximum Spanning Tree/forest of
// the input graph. Caller owns the result.
//
// Finding degree 2 spanning tree of a graph is not always
// possible. For example a star graph, i.e. a graph with n-nodes
// where one node is connected to the other n-1 nodes does not have
// a any spanning trees of degree less than n-1.Even if such a tree
// exists, finding such a tree is NP-Hard.

// We get around both of these problems by using a greedy, degree
// constrained variant of Kruskal's algorithm. We start with a graph
// G_T with the same vertex set V as the input graph G(V,E) but an
// empty edge set. We then iterate over the edges of G in decreasing
// order of weight, adding them to G_T if doing so does not create a
// cycle in G_T} and the degree of all the vertices in G_T remains
// bounded by two. This O(|E|) algorithm results in a degree-2
// spanning forest, or a collection of linear paths that span the
// graph G.
template <typename Vertex>
std::unique_ptr<WeightedGraph<Vertex>> Degree2MaximumSpanningForest(
    const WeightedGraph<Vertex>& graph) {
  // Array of edges sorted in decreasing order of their weights.
  std::vector<std::pair<double, std::pair<Vertex, Vertex>>> weighted_edges;
  auto forest = std::make_unique<WeightedGraph<Vertex>>();

  // Disjoint-set to keep track of the connected components in the
  // maximum spanning tree.
  const absl::flat_hash_set<Vertex>& vertices = graph.vertices();
  absl::flat_hash_map<Vertex, Vertex> disjoint_set;
  disjoint_set.reserve(vertices.size());

  // Sort of the edges in the graph in decreasing order of their
  // weight. Also add the vertices of the graph to the Maximum
  // Spanning Tree graph and set each vertex to be its own connected
  // component in the disjoint_set structure.
  for (const Vertex& vertex1 : vertices) {
    forest->AddVertex(vertex1, graph.VertexWeight(vertex1));
    disjoint_set[vertex1] = vertex1;

    const absl::flat_hash_set<Vertex>& neighbors = graph.Neighbors(vertex1);
    for (const Vertex& vertex2 : neighbors) {
      if (vertex1 >= vertex2) {
        continue;
      }
      const double weight = graph.EdgeWeight(vertex1, vertex2);
      weighted_edges.push_back(
          std::make_pair(weight, std::make_pair(vertex1, vertex2)));
    }
  }

  // The elements of this vector, are pairs<edge_weight,
  // edge>. Sorting it using the reverse iterators gives us the edges
  // in decreasing order of edges.
  std::sort(weighted_edges.rbegin(), weighted_edges.rend());

  // Greedily add edges to the spanning tree/forest as long as they do
  // not violate the degree/cycle constraint.
  for (int i = 0; i < weighted_edges.size(); ++i) {
    const std::pair<Vertex, Vertex>& edge = weighted_edges[i].second;
    const Vertex vertex1 = edge.first;
    const Vertex vertex2 = edge.second;

    // Check if either of the vertices are of degree 2 already, in
    // which case adding this edge will violate the degree 2
    // constraint.
    if ((forest->Neighbors(vertex1).size() == 2) ||
        (forest->Neighbors(vertex2).size() == 2)) {
      continue;
    }

    // Find the id of the connected component to which the two
    // vertices belong to. If the id is the same, it means that the
    // two of them are already connected to each other via some other
    // vertex, and adding this edge will create a cycle.
    Vertex root1 = FindConnectedComponent(vertex1, &disjoint_set);
    Vertex root2 = FindConnectedComponent(vertex2, &disjoint_set);

    if (root1 == root2) {
      continue;
    }

    // This edge can be added, add an edge in either direction with
    // the same weight as the original graph.
    const double edge_weight = graph.EdgeWeight(vertex1, vertex2);
    forest->AddEdge(vertex1, vertex2, edge_weight);
    forest->AddEdge(vertex2, vertex1, edge_weight);

    // Connected the two connected components by updating the
    // disjoint_set structure. Always connect the connected component
    // with the greater index with the connected component with the
    // smaller index. This should ensure shallower trees, for quicker
    // lookup.
    if (root2 < root1) {
      std::swap(root1, root2);
    }

    disjoint_set[root2] = root1;
  }
  return forest;
}

}  // namespace ceres::internal

#endif  // CERES_INTERNAL_GRAPH_ALGORITHMS_H_
