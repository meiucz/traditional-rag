import React from 'react'
import { ArrowUpCircle, Bot, User, XCircle } from 'lucide-react'
import ReactMarkdown from 'react-markdown'

const Chat = ({ apiBase }) => {
  const [messages, setMessages] = React.useState([])
  const [input, setInput] = React.useState('')
  const [loading, setLoading] = React.useState(false)

  const sendMessage = async () => {
    const question = input.trim()
    if (!question || loading) return

    const newMessages = [...messages, { role: 'user', content: question }]
    setMessages(newMessages)
    setInput('')
    setLoading(true)

    try {
      const res = await fetch(`${apiBase}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question,
          history: newMessages.slice(0, -1).map((m) => ({
            role: m.role,
            content: m.content,
          })),
        }),
      })

      if (!res.ok) {
        const text = await res.text()
        throw new Error(text || 'Request failed')
      }

      const data = await res.json()
      const answerMsg = {
        role: 'assistant',
        content: data.answer,
        sources: data.sources || [],
      }
      setMessages((prev) => [...prev, answerMsg])
    } catch (e) {
      console.error(e)
      alert(`Chat request failed: ${e.message}`)
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: 'Something went wrong while processing your request.',
        },
      ])
    } finally {
      setLoading(false)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  const clearConversation = () => {
    setMessages([])
  }

  return (
    <div className="flex h-[calc(100vh-6rem)] flex-col rounded-xl border border-slate-800 bg-slate-900/70">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2">
        <div className="flex items-center gap-2 text-xs text-slate-300">
          <Bot className="h-4 w-4 text-accent" />
          <span>Chat with your documents</span>
        </div>
        <button
          onClick={clearConversation}
          className="inline-flex items-center gap-1 rounded-md border border-slate-700 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
        >
          <XCircle className="h-3 w-3" />
          Clear conversation
        </button>
      </div>

      <div className="flex-1 overflow-y-auto px-4 py-3 space-y-3 text-sm">
        {messages.length === 0 && (
          <div className="mt-8 rounded-lg border border-dashed border-slate-700 bg-slate-900/70 p-4 text-xs text-slate-400">
            <p className="font-medium text-slate-200 mb-2">
              Ask questions about your documents
            </p>
            <ul className="list-disc list-inside space-y-1">
              <li>“Summarize the uploaded policy document.”</li>
              <li>“What are the main risks mentioned?”</li>
              <li>“Compare the key points across documents.”</li>
            </ul>
          </div>
        )}

        {messages.map((m, idx) => (
          <div
            key={idx}
            className={`flex gap-2 ${m.role === 'assistant' ? 'justify-start' : 'justify-end'}`}
          >
            {m.role === 'assistant' && (
              <div className="mt-1 rounded-full bg-slate-800 p-1">
                <Bot className="h-4 w-4 text-accent" />
              </div>
            )}
            <div
              className={`max-w-[85%] rounded-2xl px-3 py-2 ${
                m.role === 'assistant'
                  ? 'bg-slate-800/80 text-slate-50'
                  : 'bg-accent text-white'
              }`}
            >
              <div className="prose prose-invert prose-sm max-w-none">
                {m.role === 'assistant' ? (
                  <ReactMarkdown>{m.content}</ReactMarkdown>
                ) : (
                  <p>{m.content}</p>
                )}
              </div>
              {m.role === 'assistant' && m.sources && m.sources.length > 0 && (
                <div className="mt-2 border-t border-slate-700 pt-2 text-[11px] text-slate-300">
                  <p className="mb-1 font-medium text-slate-200">Sources</p>
                  <ul className="space-y-1">
                    {m.sources.map((s, i) => (
                      <li key={i} className="truncate">
                        <span className="text-slate-400">
                          {s.filename || s.document_id}
                        </span>
                        {typeof s.score === 'number' && (
                          <span className="ml-2 text-slate-500">
                            score: {s.score.toFixed(3)}
                          </span>
                        )}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
            {m.role === 'user' && (
              <div className="mt-1 rounded-full bg-slate-800 p-1">
                <User className="h-4 w-4 text-slate-200" />
              </div>
            )}
          </div>
        ))}
      </div>

      <form
        className="border-t border-slate-800 p-3"
        onSubmit={(e) => {
          e.preventDefault()
          sendMessage()
        }}
      >
        <div className="flex items-end gap-2">
          <textarea
            className="flex-1 resize-none rounded-xl border border-slate-700 bg-slate-900/80 px-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-accent focus:outline-none focus:ring-1 focus:ring-accent"
            rows={2}
            placeholder="Ask a question about your documents..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="mb-1 inline-flex h-9 w-9 items-center justify-center rounded-full bg-accent text-white shadow-md shadow-indigo-500/40 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <ArrowUpCircle className="h-5 w-5" />
          </button>
        </div>
        <p className="mt-1 text-[10px] text-slate-500">
          Press Enter to send, Shift+Enter for a new line.
        </p>
      </form>
    </div>
  )
}

export default Chat

