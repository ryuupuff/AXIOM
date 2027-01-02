const cells = [
  "000000000000",
  "000000000000",
  "011100000000",
  "010000022200",
  "010000020200",
  "000000022200",
  "000000000000",
  "000003000000",
  "000033300000",
  "000003000000",
  "000000000000",
  "000000000000",
];

export function GridPreview() {
  return (
    <figure className="grid-preview">
      <div className="grid-stage" aria-hidden="true">
        <div className="grid-frame">
          <div className="preview-cells">
            {cells.join("").split("").map((cell, index) => <i key={index} data-colour={cell} />)}
          </div>
        </div>
      </div>
      <figcaption><span>Synthetic grid</span><span>12 × 12</span></figcaption>
    </figure>
  );
}
