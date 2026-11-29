import assert from "node:assert/strict";
import test from "node:test";

import { RoadTraveler } from "./roads.js";
import { ROAD_GRAPH } from "./road-layout.js";
import { SITES } from "./world.js";

// The scene imports this exact graph to draw every road segment.
const graph = ROAD_GRAPH;

function distanceToSegment(position, start, end) {
  const dx = end.x - start.x;
  const dz = end.z - start.z;
  const projection = Math.max(
    0,
    Math.min(
      1,
      ((position.x - start.x) * dx + (position.z - start.z) * dz) /
        (dx * dx + dz * dz),
    ),
  );
  return Math.hypot(
    position.x - start.x - projection * dx,
    position.z - start.z - projection * dz,
  );
}

function assertOnDrawnRoad(state) {
  const distance = Math.min(
    ...graph.edges.map(([a, b]) =>
      distanceToSegment(state.position, graph.vertices[a], graph.vertices[b]),
    ),
  );
  assert.ok(distance < 1e-7, "traveler left drawn road by " + distance);
  if (state.edge !== null) {
    assert.ok(
      graph.edges.some(
        ([a, b]) =>
          (a === state.edge.a && b === state.edge.b) ||
          (a === state.edge.b && b === state.edge.a),
      ),
    );
    assert.ok(state.edge.t >= 0 && state.edge.t <= 1);
  }
  assert.ok(Number.isFinite(state.heading));
}

test("every named site pair travels through vertices and stays on drawn edges", () => {
  const traveler = new RoadTraveler(graph, { startStation: "depot" });
  for (const site of Object.keys(SITES)) {
    assert.ok(
      Object.hasOwn(graph.stations, site),
      "Missing road stop: " + site,
    );
  }
  for (const origin of Object.keys(SITES)) {
    for (const destination of Object.keys(SITES)) {
      traveler.reset(origin);
      traveler.retarget(destination);
      let steps = 0;
      while (traveler.getState().moving) {
        assertOnDrawnRoad(traveler.advance(0.29));
        if (++steps > 1000) throw new Error("Route did not finish");
      }
      const state = traveler.getState();
      assertOnDrawnRoad(state);
      assert.equal(state.arrived, true, origin + " to " + destination);
      assert.deepEqual(
        state.position,
        graph.vertices[graph.stations[destination]],
      );
    }
  }
});

test("a mid-edge retarget reverses or continues on the same road without teleporting", () => {
  const traveler = new RoadTraveler(graph);
  traveler.retarget("relay");
  const before = traveler.advance(0.44);
  assert.deepEqual([before.edge.a, before.edge.b], ["depot", "west_lower"]);
  const beforePosition = { ...before.position };
  const changed = traveler.retarget("depot");
  assert.deepEqual(changed.position, beforePosition);
  const reversed = traveler.advance(0.2);
  assertOnDrawnRoad(reversed);
  assert.deepEqual([reversed.edge.a, reversed.edge.b], ["depot", "west_lower"]);
  assert.ok(
    Math.hypot(
      reversed.position.x - graph.vertices.depot.x,
      reversed.position.z - graph.vertices.depot.z,
    ) <
      Math.hypot(
        beforePosition.x - graph.vertices.depot.x,
        beforePosition.z - graph.vertices.depot.z,
      ),
  );

  const current = { ...reversed.position };
  const continuing = traveler.retarget("northstar_projects");
  assert.deepEqual(continuing.position, current);
  let steps = 0;
  while (traveler.getState().moving) {
    assertOnDrawnRoad(traveler.advance(0.37));
    if (++steps > 1000) throw new Error("Retargeted route did not finish");
  }
  assert.deepEqual(
    traveler.getState().position,
    graph.vertices.northstar_projects,
  );
});

test("pause and manual step hold the route; overshoot clamps to the destination", () => {
  const traveler = new RoadTraveler(graph);
  traveler.retarget("harbor_press");
  traveler.pause();
  const initial = traveler.getState().position;
  assert.deepEqual(traveler.advance(100), {
    ...traveler.getState(),
    position: initial,
  });
  const stepped = traveler.step(0.4);
  assert.equal(stepped.paused, true);
  assertOnDrawnRoad(stepped);
  assert.notDeepEqual(stepped.position, initial);
  const held = traveler.advance(100);
  assert.deepEqual(held.position, stepped.position);
  traveler.resume();
  const arrived = traveler.advance(1000);
  assertOnDrawnRoad(arrived);
  assert.equal(arrived.moving, false);
  assert.equal(arrived.arrived, true);
  assert.deepEqual(arrived.position, graph.vertices.harbor_press);
  assert.deepEqual(traveler.advance(1000).position, arrived.position);
});

test("any graph vertex is a destination; invalid road geometry fails closed", () => {
  const traveler = new RoadTraveler(graph);
  traveler.retarget("east_bend");
  traveler.advance(1000);
  assert.deepEqual(traveler.getState().position, graph.vertices.east_bend);
  assert.throws(() => traveler.retarget("unknown_site"), /Unknown station/);
  assert.throws(() => traveler.advance(-1), /non-negative/);
  assert.throws(
    () =>
      new RoadTraveler({
        ...graph,
        edges: [...graph.edges, ["depot", "west_lower"]],
      }),
    /Duplicate road edge/,
  );
  assert.throws(
    () =>
      new RoadTraveler({
        ...graph,
        edges: graph.edges.filter(([a]) => a !== "depot"),
      }),
    /connect through drawn road edges/,
  );
});
