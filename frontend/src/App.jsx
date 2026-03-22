import React from 'react'
import { Database, MessageCircle, Trash2 } from 'lucide-react'
import Chat from './components/Chat'

// Backend API URL - use env in dev to override (e.g. VITE_API_BASE_URL=http://127.0.0.1:8000)
const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8001'

export default function App() {
  const [stats, setStats] = React.useState(null)
  const [loadingStats, setLoadingStats] = React.useState(false)
  const [uploading, setUploading] = React.useState(false)

  const fetchStats = async () => {
    try {
      setLoadingStats(true)
      const res = await fetch(`${API_BASE}/read/stats`)
      if (!res.ok) throw new Error('Failed to load stats')
      const data = await res.json()
      setStats(data)
    } catch (e) {
      console.error(e)
    } finally {
      setLoadingStats(false)
    }
  }

  React.useEffect(() => {
    fetchStats()
  }, [])

  const handleUpload = async (file) => {
    if (!file) return

    // STEP 1.1: Validate file size before upload (500MB limit)
    const MAX_FILE_SIZE = 500 * 1024 * 1024 // 500MB
    if (file.size > MAX_FILE_SIZE) {
      alert(`File too large. Maximum size is ${MAX_FILE_SIZE / (1024 * 1024)}MB`)
      return
    }

    // STEP 1.2: Create FormData to send file
    const formData = new FormData()
    formData.append('file', file)

    try {
      // STEP 1.3: Show loading state
      setUploading(true)

      // STEP 1.4: Send POST request to backend
      const res = await fetch(`${API_BASE}/create/upload`, {
        method: 'POST',
        body: formData,
      })

      if (!res.ok) {
        const text = await res.text()
        throw new Error(text || 'Upload failed')
      }

      // STEP 1.5: Parse response and show success message
      const result = await res.json()
      await fetchStats()  // Update vector count display

      // Show success message
      alert(`✅ Successfully uploaded "${file.name}". Created ${result.chunks_indexed} chunks.`)

    } catch (e) {
      // STEP 1.6: Handle errors
      console.error('Upload error:', e)
      const isNetworkError = e.message === 'Failed to fetch' || e.name === 'TypeError'
      if (isNetworkError) {
        alert(
          `Cannot reach the backend at ${API_BASE}.\n\n` +
          '1. Start the backend: in the backend folder run "python start.py"\n' +
          '2. Ensure it is running at http://localhost:8000 (or set VITE_API_BASE_URL)\n' +
          '3. Check the browser console for details.'
        )
      } else {
        alert(`Upload failed: ${e.message}`)
      }
    } finally {
      setUploading(false)
    }
  }

  const handleClearIndex = async () => {
    if (!window.confirm('Clear all vectors from the index?')) return
    try {
      await fetch(`${API_BASE}/delete/all`, { method: 'DELETE' })
      await fetchStats()
    } catch (e) {
      console.error(e)
    }
  }


  return (
    <div className="min-h-screen flex flex-col">
      <header className="border-b border-slate-800 bg-slate-950/80 backdrop-blur">
        <div className="max-w-5xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <MessageCircle className="h-6 w-6 text-accent" />
            <div>
              <h1 className="text-lg font-semibold">RAG System Chat</h1>
              <p className="text-xs text-slate-400">
                Retrieval-Augmented Generation - TASK-1
              </p>
            </div>
          </div>
          <div className="flex items-center gap-4 text-xs">
            <div className="flex items-center gap-1 text-slate-300">
              <Database className="h-4 w-4" />
              {loadingStats ? (
                <span>Loading...</span>
              ) : (
                <span>
                  {stats ? `${stats.total_vectors} vectors` : 'No stats'}
                </span>
              )}
            </div>
            <button
              onClick={handleClearIndex}
              className="inline-flex items-center gap-1 rounded-md border border-red-500/40 px-2 py-1 text-[11px] text-red-300 hover:bg-red-500/10"
            >
              <Trash2 className="h-3 w-3" />
              Clear index
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 flex flex-col">
        <div className="max-w-5xl mx-auto px-4 py-4 flex flex-col gap-4 lg:flex-row lg:gap-6">
          <section className="w-full lg:w-72 flex-shrink-0 space-y-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <h2 className="text-sm font-semibold mb-2">Upload document</h2>
              <p className="text-xs text-slate-400 mb-3">
                PDF, TXT, DOCX, XLSX, or CSV. Uploaded documents are chunked, embedded with Gemini,
                and stored in Pinecone.
              </p>
              <label className="block">
                <div className="flex h-24 cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-slate-900/70 text-center text-xs text-slate-400 hover:border-accent hover:bg-slate-900">
                  <span className="font-medium text-slate-200">
                    {uploading ? 'Uploading…' : 'Click to choose a file'}
                  </span>
                  <span className="mt-1 text-[11px] text-slate-500">
                    Max ~500MB recommended
                  </span>
                </div>
                <input
                  type="file"
                  className="hidden"
                  accept=".pdf,.txt,.docx,.xlsx,.xls,.csv"
                  onChange={(e) => handleUpload(e.target.files?.[0])}
                  disabled={uploading}
                />
              </label>
            </div>
          </section>

          <section className="flex-1 min-w-0">
            <Chat apiBase={API_BASE} />
          </section>
        </div>
      </main>
    </div>
  )
}
