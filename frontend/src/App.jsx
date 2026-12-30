import { useEffect, useRef, useState } from 'react'
import { analyzeImage, validateFile } from './api.js'
import ShapeList from './components/ShapeList.jsx'
import Summary from './components/Summary.jsx'
import UploadArea from './components/UploadArea.jsx'

export default function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const request = useRef(null)

  // Create a preview URL for the chosen file and release it afterwards.
  useEffect(() => {
    if (!file) return setPreview('')
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function selectFile(next) {
    request.current?.abort() // ignore an answer for the previous image
    setLoading(false)
    setResult(null)
    const problem = next ? validateFile(next) : null
    setError(problem ?? '')
    setFile(problem ? null : next)
  }

  async function analyze() {
    const controller = new AbortController()
    request.current = controller
    setLoading(true)
    setError('')
    setResult(null)
    try {
      setResult(await analyzeImage(file, controller.signal))
    } catch (failure) {
      if (failure.name !== 'AbortError') setError(failure.message)
    } finally {
      if (request.current === controller) setLoading(false)
    }
  }

  return (
    <>
      <header>
        <h1>Geometric Shape Recognition</h1>
        <p>
          Recognises circles, triangles, squares, pentagons, hexagons and stars,
          using a LightGBM model trained for this project.
        </p>
      </header>

      <main>
        <section className="card">
          <h2>Upload</h2>
          <UploadArea onFile={selectFile} />
          <p className="hint">
            Use flat shapes on a plain, contrasting background that do not touch.
          </p>
          {error && <p className="error" role="alert">{error}</p>}
          <div className="actions">
            <button onClick={analyze} disabled={!file || loading}>
              {loading && <span className="spinner" />}
              {loading ? 'Analyzing…' : 'Analyze Shapes'}
            </button>
            <button className="secondary" onClick={() => selectFile(null)} disabled={!file}>
              Clear
            </button>
          </div>
        </section>

        {/* preview lags one render behind file, so both must be checked */}
        {file && preview && (
          <div className="images">
            <figure className="card">
              <figcaption>Your image: {file.name}</figcaption>
              <img src={preview} alt="Uploaded" />
            </figure>
            {result && (
              <figure className="card">
                <figcaption>Detected shapes</figcaption>
                <img src={result.processed_image} alt="Shapes with bounding boxes" />
              </figure>
            )}
          </div>
        )}

        {result && result.total_shapes === 0 && (
          <p className="notice">
            No shapes were found. Try an image with a plain background and clear contrast.
          </p>
        )}
        {result && result.total_shapes > 0 && (
          <div className="results">
            <Summary total={result.total_shapes} counts={result.counts} />
            <ShapeList results={result.results} />
          </div>
        )}
      </main>
    </>
  )
}
