import { useState } from 'react'
import { ACCEPTED_TYPES, MAX_SIZE_MB } from '../api.js'

/** Drag-and-drop area that also opens the file browser when clicked. */
export default function UploadArea({ onFile }) {
  const [dragging, setDragging] = useState(false)

  function handleDrop(event) {
    event.preventDefault()
    setDragging(false)
    const file = event.dataTransfer.files[0]
    if (file) onFile(file)
  }

  function handleChange(event) {
    const file = event.target.files[0]
    if (file) onFile(file)
    event.target.value = '' // allows choosing the same file again
  }

  return (
    <label
      className={dragging ? 'dropzone dragging' : 'dropzone'}
      onDragOver={(event) => {
        event.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <input type="file" accept={ACCEPTED_TYPES.join(',')} onChange={handleChange} />
      <strong>Drop an image here</strong>
      <span>or click to browse (PNG, JPEG, BMP, WEBP, up to {MAX_SIZE_MB} MB)</span>
    </label>
  )
}
