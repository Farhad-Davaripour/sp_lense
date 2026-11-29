// Keep the caption attached to the rover while leaving the destination facade visible.
export function placeCaption(
  anchor,
  destination,
  width,
  height,
  viewportWidth,
  viewportHeight,
) {
  const clampX = (x) => Math.max(4, Math.min(viewportWidth - width - 4, x));
  const top = Math.max(
    4,
    Math.min(viewportHeight - height - 7, anchor.y - height - 9),
  );
  const centered = clampX(anchor.x - width / 2);
  if (!destination) return { left: centered, top };
  const overlapY = Math.max(
    0,
    Math.min(top + height, destination.bottom) - Math.max(top, destination.top),
  );
  const score = (left) => {
    const overlapX = Math.max(
      0,
      Math.min(left + width, destination.right) -
        Math.max(left, destination.left),
    );
    return overlapX * overlapY + Math.abs(left - centered) * 3;
  };
  const candidates = [
    centered,
    clampX(anchor.x - width + 8),
    clampX(anchor.x - 8),
  ];
  return {
    left: candidates.reduce((a, b) => (score(b) < score(a) ? b : a)),
    top,
  };
}
