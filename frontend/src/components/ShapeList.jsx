// Below this confidence the result is flagged for the user to check.
const LOW_CONFIDENCE = 80

/** One row per detected shape, in the order returned by the backend. */
export default function ShapeList({ results }) {
  const unsure = results.some((result) => result.confidence < LOW_CONFIDENCE)

  return (
    <section className="card">
      <h2>Detected shapes</h2>
      {unsure && (
        <p className="notice">
          Results marked "check" have low confidence. Please verify them.
        </p>
      )}
      <div className="scroll">
        <table className="list">
          <thead>
            <tr>
              <th>#</th>
              <th>Shape</th>
              <th>Confidence</th>
              <th>Position (x, y)</th>
              <th>Size (w × h)</th>
            </tr>
          </thead>
          <tbody>
            {results.map(({ shape, confidence, bounding_box: box }, index) => (
              <tr key={index}>
                <td>{index + 1}</td>
                <td className="name">{shape}</td>
                <td>
                  {confidence.toFixed(1)}%
                  {confidence < LOW_CONFIDENCE && <b className="flag">⚠ check</b>}
                </td>
                <td>{box.x}, {box.y}</td>
                <td>{box.width} × {box.height}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
