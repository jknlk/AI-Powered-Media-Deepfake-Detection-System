import axios from "axios";

const BASE = "/api/v1";

/**
 * Upload a file for deepfake analysis.
 * @param {File} file
 * @param {function} onProgress - progress callback (0–100)
 */
export async function detectMedia(file, onProgress) {
  const form = new FormData();
  form.append("file", file);

  const { data } = await axios.post(`${BASE}/detect`, form, {
    headers: { "Content-Type": "multipart/form-data" },
    onUploadProgress: (e) => {
      if (onProgress && e.total) {
        onProgress(Math.round((e.loaded * 100) / e.total));
      }
    },
  });
  return data;
}

/** Fetch all past detection results */
export async function getHistory() {
  const { data } = await axios.get(`${BASE}/history`);
  return data;
}

/** Fetch aggregate stats */
export async function getStats() {
  const { data } = await axios.get(`${BASE}/stats`);
  return data;
}

/** Delete a detection record */
export async function deleteResult(id) {
  await axios.delete(`${BASE}/history/${id}`);
}
