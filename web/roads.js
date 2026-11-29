/**
 * Road-constrained movement in the same x/z plane as the rendered road mesh.
 *
 * The renderer supplies the graph: every straight drawn segment is one edge,
 * and every bend or junction is an explicit vertex. The traveler never cuts
 * between nonadjacent vertices. Distances are scene units, not milliseconds.
 */
const EPSILON = 1e-9;

function record(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function point(value) {
  return (
    record(value) &&
    typeof value.x === "number" &&
    Number.isFinite(value.x) &&
    typeof value.z === "number" &&
    Number.isFinite(value.z)
  );
}

function length(a, b) {
  return Math.hypot(b.x - a.x, b.z - a.z);
}

function validateDistance(distance) {
  if (
    typeof distance !== "number" ||
    !Number.isFinite(distance) ||
    distance < 0
  ) {
    throw new RangeError(
      "Travel distance must be a finite non-negative number",
    );
  }
}

function buildGraph(input) {
  if (
    !record(input) ||
    !record(input.vertices) ||
    !Array.isArray(input.edges) ||
    !record(input.stations)
  ) {
    throw new TypeError("Road graph needs vertices, edges, and stations");
  }
  const vertices = new Map();
  for (const [id, coordinate] of Object.entries(input.vertices)) {
    if (!id || !point(coordinate)) {
      throw new TypeError(
        "Each road vertex needs an ID and finite x/z coordinates",
      );
    }
    vertices.set(id, { x: coordinate.x, z: coordinate.z });
  }
  if (vertices.size < 2 || input.edges.length === 0) {
    throw new RangeError("Road graph needs connected vertices and edges");
  }

  const adjacency = new Map([...vertices.keys()].map((id) => [id, []]));
  const seen = new Set();
  for (const edge of input.edges) {
    if (
      !Array.isArray(edge) ||
      edge.length !== 2 ||
      typeof edge[0] !== "string" ||
      typeof edge[1] !== "string"
    ) {
      throw new TypeError("Each road edge must contain two vertex IDs");
    }
    const [a, b] = edge;
    if (!vertices.has(a) || !vertices.has(b) || a === b) {
      throw new RangeError("Road edges must join distinct known vertices");
    }
    const key = [a, b].sort().join("\u0000");
    if (seen.has(key)) {
      throw new RangeError("Duplicate road edge");
    }
    seen.add(key);
    const distance = length(vertices.get(a), vertices.get(b));
    if (distance <= EPSILON) {
      throw new RangeError("Road edges must have nonzero length");
    }
    adjacency.get(a).push({ id: b, distance });
    adjacency.get(b).push({ id: a, distance });
  }
  for (const neighbors of adjacency.values()) {
    neighbors.sort((a, b) => a.id.localeCompare(b.id));
  }

  const stations = new Map();
  for (const [name, vertex] of Object.entries(input.stations)) {
    if (!name || typeof vertex !== "string" || !vertices.has(vertex)) {
      throw new RangeError("Each station must reference a known road vertex");
    }
    stations.set(name, vertex);
  }
  if (stations.size === 0) {
    throw new RangeError("Road graph needs at least one station");
  }

  const graph = { vertices, adjacency, stations };
  const stationVertices = [...new Set(stations.values())];
  for (const destination of stationVertices.slice(1)) {
    if (shortestPath(graph, stationVertices[0], destination) === null) {
      throw new RangeError(
        "All stations must connect through drawn road edges",
      );
    }
  }
  return graph;
}

function shortestPath(graph, start, end) {
  const distance = new Map(
    [...graph.vertices.keys()].map((id) => [id, Infinity]),
  );
  const previous = new Map();
  const remaining = new Set(graph.vertices.keys());
  distance.set(start, 0);

  while (remaining.size > 0) {
    let current = null;
    for (const id of remaining) {
      if (
        current === null ||
        distance.get(id) < distance.get(current) - EPSILON ||
        (Math.abs(distance.get(id) - distance.get(current)) <= EPSILON &&
          id.localeCompare(current) < 0)
      ) {
        current = id;
      }
    }
    if (current === null || !Number.isFinite(distance.get(current))) break;
    if (current === end) break;
    remaining.delete(current);
    for (const neighbor of graph.adjacency.get(current)) {
      if (!remaining.has(neighbor.id)) continue;
      const candidate = distance.get(current) + neighbor.distance;
      const prior = distance.get(neighbor.id);
      if (
        candidate < prior - EPSILON ||
        (Math.abs(candidate - prior) <= EPSILON &&
          (previous.get(neighbor.id) === undefined ||
            current.localeCompare(previous.get(neighbor.id)) < 0))
      ) {
        distance.set(neighbor.id, candidate);
        previous.set(neighbor.id, current);
      }
    }
  }
  if (!Number.isFinite(distance.get(end))) return null;
  const vertices = [end];
  while (vertices[0] !== start) {
    const parent = previous.get(vertices[0]);
    if (parent === undefined) return null;
    vertices.unshift(parent);
  }
  return { vertices, distance: distance.get(end) };
}

export class RoadTraveler {
  constructor(graph, { startStation = "depot" } = {}) {
    this._graph = buildGraph(graph);
    this._startStation = startStation;
    this._paused = false;
    this._heading = 0;
    this.reset(startStation);
  }

  _resolve(name) {
    if (typeof name !== "string") {
      throw new TypeError("Destination must be a station or road vertex ID");
    }
    const vertex =
      this._graph.stations.get(name) ??
      (this._graph.vertices.has(name) ? name : null);
    if (vertex === null) {
      throw new RangeError("Unknown station or road vertex: " + name);
    }
    return vertex;
  }

  reset(start = this._startStation) {
    const vertex = this._resolve(start);
    this._vertex = vertex;
    this._edge = null;
    this._position = { ...this._graph.vertices.get(vertex) };
    this._target = null;
    this._targetVertex = null;
    this._waypoints = [];
    this._paused = false;
    this._heading = 0;
    return this.getState();
  }

  /**
   * Set a destination from any vertex or a named station. A mid-edge turn
   * starts at the current point and may continue to either endpoint or reverse
   * along that same edge before taking a shortest connected road route.
   */
  retarget(destination) {
    const targetVertex = this._resolve(destination);
    let waypoints;
    if (this._edge === null) {
      const path = shortestPath(this._graph, this._vertex, targetVertex);
      if (path === null)
        throw new RangeError("Road destination is disconnected");
      waypoints = path.vertices.slice(1);
    } else {
      const { a, b, t } = this._edge;
      const span = length(
        this._graph.vertices.get(a),
        this._graph.vertices.get(b),
      );
      const viaA = shortestPath(this._graph, a, targetVertex);
      const viaB = shortestPath(this._graph, b, targetVertex);
      const costA = viaA === null ? Infinity : t * span + viaA.distance;
      const costB = viaB === null ? Infinity : (1 - t) * span + viaB.distance;
      if (!Number.isFinite(Math.min(costA, costB))) {
        throw new RangeError("Road destination is disconnected");
      }
      const endpoint = costA <= costB ? a : b;
      const path = endpoint === a ? viaA : viaB;
      waypoints = [endpoint, ...path.vertices.slice(1)];
    }
    this._target = destination;
    this._targetVertex = targetVertex;
    this._waypoints = waypoints;
    return this.getState();
  }

  pause() {
    this._paused = true;
    return this.getState();
  }

  resume() {
    this._paused = false;
    return this.getState();
  }

  _travel(distance) {
    let remaining = distance;
    while (remaining > EPSILON && this._waypoints.length > 0) {
      const next = this._waypoints[0];
      const endpoint = this._graph.vertices.get(next);
      const segment = length(this._position, endpoint);
      if (segment <= EPSILON || remaining + EPSILON >= segment) {
        if (segment > EPSILON) {
          this._heading = Math.atan2(
            endpoint.x - this._position.x,
            endpoint.z - this._position.z,
          );
        }
        this._position = { ...endpoint };
        this._edge = null;
        this._vertex = next;
        this._waypoints.shift();
        remaining = Math.max(0, remaining - segment);
        continue;
      }
      this._heading = Math.atan2(
        endpoint.x - this._position.x,
        endpoint.z - this._position.z,
      );
      if (this._edge === null) {
        this._edge = { a: this._vertex, b: next, t: remaining / segment };
      } else if (next === this._edge.a) {
        this._edge.t *= 1 - remaining / segment;
      } else if (next === this._edge.b) {
        this._edge.t += ((1 - this._edge.t) * remaining) / segment;
      } else {
        throw new Error("Road route left its current edge");
      }
      this._vertex = null;
      const a = this._graph.vertices.get(this._edge.a);
      const b = this._graph.vertices.get(this._edge.b);
      this._position = {
        x: a.x + (b.x - a.x) * this._edge.t,
        z: a.z + (b.z - a.z) * this._edge.t,
      };
      remaining = 0;
    }
  }

  advance(distance) {
    validateDistance(distance);
    if (!this._paused) this._travel(distance);
    return this.getState();
  }

  /** Manual distance step stays paused and may override the UI's time pacing. */
  step(distance = 1) {
    validateDistance(distance);
    this._paused = true;
    this._travel(distance);
    return this.getState();
  }

  getState() {
    const station =
      this._vertex === null
        ? null
        : ([...this._graph.stations].find(
            ([, vertex]) => vertex === this._vertex,
          )?.[0] ?? null);
    return {
      position: { ...this._position },
      edge: this._edge === null ? null : { ...this._edge },
      vertex: this._vertex,
      station,
      target: this._target,
      targetVertex: this._targetVertex,
      waypoints: [...this._waypoints],
      heading: this._heading,
      paused: this._paused,
      moving: this._waypoints.length > 0,
      arrived:
        this._targetVertex !== null && this._vertex === this._targetVertex,
    };
  }
}
