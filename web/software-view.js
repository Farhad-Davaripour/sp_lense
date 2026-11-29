// Canvas2D fallback for the same three.js scene, camera and rover used by WebGL.
// This is a display renderer only. It has no station map, route graph or game state.
import { Matrix3, Matrix4 } from "./vendor/three/three.module.min.js";

const MAX_FACES = 7200;
const MAX_LINES = 2400;
const MAX_INSTANCES = 240;
const MIN_AREA = 0.3;
const LIGHT = [0.43, 0.84, 0.33];

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const linearToSrgb = (value) =>
  value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055;

function rgb(color, fallback = 0x8396a5) {
  const hex = color?.getHex?.() ?? fallback;
  return [(hex >>> 16) & 255, (hex >>> 8) & 255, hex & 255];
}

function projectPositions(attribute, matrix, width, height) {
  const result = new Float32Array(attribute.count * 4);
  const e = matrix.elements;
  for (let index = 0; index < attribute.count; index += 1) {
    const x = attribute.getX(index),
      y = attribute.getY(index),
      z = attribute.getZ(index);
    const w = e[3] * x + e[7] * y + e[11] * z + e[15];
    const offset = index * 4;
    if (w <= 0.0001 || !Number.isFinite(w)) {
      result[offset] = NaN;
      continue;
    }
    const nx = (e[0] * x + e[4] * y + e[8] * z + e[12]) / w;
    const ny = (e[1] * x + e[5] * y + e[9] * z + e[13]) / w;
    const nz = (e[2] * x + e[6] * y + e[10] * z + e[14]) / w;
    result[offset] = (nx + 1) * width * 0.5;
    result[offset + 1] = (1 - ny) * height * 0.5;
    result[offset + 2] = nz;
    result[offset + 3] = w;
  }
  return result;
}

function outsideView(points, indices, width, height) {
  const xs = indices.map((index) => points[index * 4]);
  const ys = indices.map((index) => points[index * 4 + 1]);
  if (xs.some((value) => !Number.isFinite(value))) return true;
  return (
    xs.every((value) => value < -width * 0.2) ||
    xs.every((value) => value > width * 1.2) ||
    ys.every((value) => value < -height * 0.2) ||
    ys.every((value) => value > height * 1.2)
  );
}

function faceShade(position, indices, normalMatrix) {
  const [a, b, c] = indices;
  const ax = position.getX(a),
    ay = position.getY(a),
    az = position.getZ(a);
  const ux = position.getX(b) - ax,
    uy = position.getY(b) - ay,
    uz = position.getZ(b) - az;
  const vx = position.getX(c) - ax,
    vy = position.getY(c) - ay,
    vz = position.getZ(c) - az;
  const x = uy * vz - uz * vy,
    y = uz * vx - ux * vz,
    z = ux * vy - uy * vx;
  const e = normalMatrix.elements;
  const nx = e[0] * x + e[3] * y + e[6] * z;
  const ny = e[1] * x + e[4] * y + e[7] * z;
  const nz = e[2] * x + e[5] * y + e[8] * z;
  const length = Math.hypot(nx, ny, nz) || 1;
  return (
    0.58 +
    0.31 * Math.abs((nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]) / length) +
    0.11 * Math.max(0, ny / length)
  );
}

function materialAt(object, offset) {
  if (!Array.isArray(object.material)) return object.material;
  const group = object.geometry.groups.find(
    (item) => offset >= item.start && offset < item.start + item.count,
  );
  return object.material[group?.materialIndex ?? 0] ?? object.material[0];
}

/**
 * A small WebGLRenderer-compatible surface for restricted browsers.
 * The caller owns camera controls, scene updates and animation scheduling.
 */
export function createSoftwareRenderer(
  canvas = globalThis.document?.createElement("canvas"),
) {
  if (!canvas?.getContext) throw new TypeError("A canvas is required.");
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) throw new Error("Canvas2D is unavailable.");

  let width = Math.max(1, canvas.clientWidth || canvas.width || 640);
  let height = Math.max(1, canvas.clientHeight || canvas.height || 480);
  let pixelRatio = 1;
  let clearColor = null;
  let loop = null;
  let frame = null;
  const instanceMatrix = new Matrix4();

  const renderer = {
    domElement: canvas,
    shadowMap: { enabled: false },
    isSoftwareRenderer: true,
    setSize(nextWidth, nextHeight, updateStyle = true) {
      width = Math.max(1, Math.round(nextWidth));
      height = Math.max(1, Math.round(nextHeight));
      canvas.width = Math.max(1, Math.round(width * pixelRatio));
      canvas.height = Math.max(1, Math.round(height * pixelRatio));
      if (updateStyle && canvas.style) {
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
      }
    },
    setPixelRatio(value) {
      pixelRatio = clamp(Number.isFinite(value) ? value : 1, 1, 2);
      renderer.setSize(width, height, false);
    },
    getPixelRatio() {
      return pixelRatio;
    },
    setClearColor(value) {
      clearColor = value;
    },
    setAnimationLoop(callback) {
      if (frame !== null) globalThis.cancelAnimationFrame?.(frame);
      loop = typeof callback === "function" ? callback : null;
      if (loop) {
        const tick = (time) => {
          if (!loop) return;
          loop(time);
          frame = globalThis.requestAnimationFrame?.(tick) ?? null;
        };
        frame = globalThis.requestAnimationFrame?.(tick) ?? null;
      }
    },
    dispose() {
      loop = null;
      if (frame !== null) globalThis.cancelAnimationFrame?.(frame);
      frame = null;
    },
    render(scene, camera) {
      if (!scene?.traverseVisible || !camera?.projectionMatrix) {
        throw new TypeError("A three.js scene and camera are required.");
      }
      scene.updateMatrixWorld(true);
      camera.updateMatrixWorld(true);
      const viewProjection = new Matrix4().multiplyMatrices(
        camera.projectionMatrix,
        camera.matrixWorldInverse,
      );
      const primitives = [];

      function collect(node, world) {
        const geometry = node.geometry;
        const position = geometry?.getAttribute?.("position");
        if (!position) return;
        const modelProjection = new Matrix4().multiplyMatrices(
          viewProjection,
          world,
        );
        const points = projectPositions(
          position,
          modelProjection,
          width,
          height,
        );
        const index = geometry.index;
        const count = index?.count ?? position.count;
        const start = Math.max(0, geometry.drawRange?.start ?? 0);
        const end = Math.min(
          count,
          Number.isFinite(geometry.drawRange?.count)
            ? start + geometry.drawRange.count
            : count,
        );

        if (node.isMesh) {
          const normalMatrix = new Matrix3().getNormalMatrix(world);
          for (let offset = start; offset + 2 < end; offset += 3) {
            const ids = [
              index ? index.getX(offset) : offset,
              index ? index.getX(offset + 1) : offset + 1,
              index ? index.getX(offset + 2) : offset + 2,
            ];
            if (outsideView(points, ids, width, height)) continue;
            const [a, b, c] = ids.map((id) => [
              points[id * 4],
              points[id * 4 + 1],
            ]);
            const signedArea =
              (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            const area = Math.abs(signedArea) * 0.5;
            if (area < MIN_AREA || !Number.isFinite(area)) continue;
            const material = materialAt(node, offset);
            if (
              !material ||
              material.visible === false ||
              material.opacity === 0
            )
              continue;
            const shade = faceShade(position, ids, normalMatrix);
            const color = rgb(material.color);
            const vertexColor = geometry.getAttribute("color");
            if (material.vertexColors && vertexColor) {
              for (let channel = 0; channel < 3; channel += 1) {
                const get = ["getX", "getY", "getZ"][channel];
                const average =
                  ids.reduce((sum, id) => sum + vertexColor[get](id), 0) / 3;
                color[channel] *= clamp(linearToSrgb(average), 0, 1);
              }
            }
            primitives.push({
              kind: "face",
              points: [a, b, c],
              area,
              depth: ids.reduce((sum, id) => sum + points[id * 4 + 3], 0) / 3,
              fill: `rgb(${color.map((value) => Math.round(clamp(value * shade, 0, 255))).join(",")})`,
              alpha: material.transparent
                ? clamp(material.opacity ?? 1, 0, 1)
                : 1,
            });
          }
        } else if (node.isLine) {
          const material = Array.isArray(node.material)
            ? node.material[0]
            : node.material;
          const color = rgb(material?.color);
          const step = node.isLineSegments ? 2 : 1;
          for (let offset = start; offset + 1 < end; offset += step) {
            const ids = [
              index ? index.getX(offset) : offset,
              index ? index.getX(offset + 1) : offset + 1,
            ];
            if (outsideView(points, ids, width, height)) continue;
            primitives.push({
              kind: "line",
              points: ids.map((id) => [points[id * 4], points[id * 4 + 1]]),
              depth: ids.reduce((sum, id) => sum + points[id * 4 + 3], 0) / 2,
              stroke: `rgb(${color.join(",")})`,
              alpha: clamp(material?.opacity ?? 1, 0, 1),
            });
          }
          if (node.isLineLoop && end - start > 2) {
            const ids = [
              index ? index.getX(end - 1) : end - 1,
              index ? index.getX(start) : start,
            ];
            if (!outsideView(points, ids, width, height)) {
              primitives.push({
                kind: "line",
                points: ids.map((id) => [points[id * 4], points[id * 4 + 1]]),
                depth: ids.reduce((sum, id) => sum + points[id * 4 + 3], 0) / 2,
                stroke: `rgb(${color.join(",")})`,
                alpha: clamp(material?.opacity ?? 1, 0, 1),
              });
            }
          }
        }
      }

      scene.traverseVisible((node) => {
        if (!node.isMesh && !node.isLine) return;
        if (node.isInstancedMesh) {
          const stride = Math.max(1, Math.ceil(node.count / MAX_INSTANCES));
          for (let index = 0; index < node.count; index += stride) {
            node.getMatrixAt(index, instanceMatrix);
            collect(
              node,
              new Matrix4().multiplyMatrices(node.matrixWorld, instanceMatrix),
            );
          }
        } else {
          collect(node, node.matrixWorld);
        }
      });

      const faces = primitives.filter((item) => item.kind === "face");
      const lines = primitives.filter((item) => item.kind === "line");
      if (faces.length > MAX_FACES)
        faces.sort((a, b) => b.area - a.area).length = MAX_FACES;
      if (lines.length > MAX_LINES) lines.length = MAX_LINES;
      const visible = faces.concat(lines).sort((a, b) => b.depth - a.depth);

      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      context.clearRect(0, 0, width, height);
      const background =
        clearColor?.getStyle?.() ??
        (typeof clearColor === "string"
          ? clearColor
          : (scene.background?.getStyle?.() ?? "#0c2033"));
      context.fillStyle = background;
      context.fillRect(0, 0, width, height);
      for (const item of visible) {
        context.globalAlpha = item.alpha;
        context.beginPath();
        context.moveTo(...item.points[0]);
        for (let index = 1; index < item.points.length; index += 1) {
          context.lineTo(...item.points[index]);
        }
        if (item.kind === "face") {
          context.closePath();
          context.fillStyle = item.fill;
          context.fill();
        } else {
          context.strokeStyle = item.stroke;
          context.lineWidth = 1.5;
          context.stroke();
        }
      }
      context.globalAlpha = 1;
    },
  };
  renderer.setSize(width, height, false);
  return renderer;
}
