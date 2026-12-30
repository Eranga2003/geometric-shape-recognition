const SHAPES = ['circle', 'triangle', 'square', 'pentagon', 'hexagon', 'star']

/** Total count and a bar chart of how many of each shape were found. */
export default function Summary({ total, counts }) {
  const largest = Math.max(1, ...Object.values(counts))

  return (
    <section className="card">
      <h2>Summary</h2>
      <p className="total">
        <span>{total}</span> {total === 1 ? 'shape' : 'shapes'} detected
      </p>
      <h3>Shape distribution</h3>
      <table className="chart">
        <thead className="visually-hidden">
          <tr>
            <th>Shape</th>
            <th>Quantity</th>
          </tr>
        </thead>
        <tbody>
          {SHAPES.map((shape) => {
            const count = counts[shape] ?? 0
            return (
              <tr key={shape} title={`${shape}: ${count} of ${total}`}>
                <th scope="row">{shape}</th>
                <td>
                  <div className="track">
                    {count > 0 && (
                      <div className="bar" style={{ width: `${(count / largest) * 85}%` }} />
                    )}
                    <span>{count}</span>
                  </div>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}
