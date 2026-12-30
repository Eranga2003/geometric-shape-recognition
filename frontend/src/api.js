export const ACCEPTED_TYPES = ['image/png', 'image/jpeg', 'image/bmp', 'image/webp']
export const MAX_SIZE_MB = 5

/** Returns an error message for an unsuitable file, or null if it is fine. */
export function validateFile(file) {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return 'Please choose a PNG, JPEG, BMP or WEBP image.'
  }
  if (file.size > MAX_SIZE_MB * 1024 * 1024) {
    return `The image is larger than ${MAX_SIZE_MB} MB.`
  }
  return null
}

/** Sends the image to the backend and returns the prediction. */
export async function analyzeImage(file, signal) {
  const form = new FormData()
  form.append('image', file)
  const unreachable = 'Cannot reach the backend. Is "python backend/app.py" running?'

  let response
  try {
    response = await fetch('/api/predict', { method: 'POST', body: form, signal })
  } catch (error) {
    if (error.name === 'AbortError') throw error
    throw new Error(unreachable)
  }

  // Flask always answers with JSON; anything else means it was not reached.
  const body = await response.json().catch(() => null)
  if (!response.ok || !body) {
    throw new Error(body?.error ?? unreachable)
  }
  return body
}
