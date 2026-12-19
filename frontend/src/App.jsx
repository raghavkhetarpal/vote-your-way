import React, { useState, useEffect } from 'react'
import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom'
import {
  LayoutDashboard, Database, FileText, Layers,
  Cpu, Search, BookOpen, Moon, Sun, Menu, ChevronLeft
} from 'lucide-react'
import {
  OverviewPage,
  DatasetPage,
  CoveragePage,
  PledgeAnalysisPage,
  ModelPerformancePage,
  RetrievalEvalPage,
  MethodologyPage,
} from './pages/ResearchDashboardPages.jsx'

const navItems = [
  { to: '/',            icon: LayoutDashboard, label: 'Overview'             },
  { to: '/dataset',     icon: Database,        label: 'Dataset'              },
  { to: '/coverage',    icon: FileText,        label: 'Manifesto Coverage'   },
  { to: '/pledges',     icon: Layers,          label: 'Pledge Analysis'      },
  { to: '/models',      icon: Cpu,             label: 'Model Performance'    },
  { to: '/retrieval',   icon: Search,          label: 'Retrieval Evaluation' },
  { to: '/methodology', icon: BookOpen,        label: 'Methodology'          },
]

export default function App() {
  const [dark, setDark] = useState(() => localStorage.getItem('theme') === 'dark')
  const [sidebarOpen, setSidebarOpen] = useState(true)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('theme', dark ? 'dark' : 'light')
  }, [dark])

  return (
    <BrowserRouter>
      <div className="min-h-screen flex" style={{ background: 'var(--color-bg)' }}>
        <aside
          style={{
            width: sidebarOpen ? 236 : 0,
            minWidth: sidebarOpen ? 236 : 0,
            overflow: 'hidden',
            background: 'var(--color-surface)',
            borderRight: sidebarOpen ? '1px solid var(--color-border)' : 'none',
            display: 'flex',
            flexDirection: 'column',
            transition: 'width 0.25s ease, min-width 0.25s ease',
          }}
        >
          <div style={{ padding: '26px 20px 20px', borderBottom: '1px solid var(--color-border)', whiteSpace: 'nowrap' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <div>
                <div style={{
                  fontFamily: "'Cormorant Garamond', Georgia, serif",
                  fontSize: 21, fontWeight: 700, letterSpacing: '-0.02em',
                  color: 'var(--color-text)', lineHeight: 1.1,
                }}>
                  Vote Your Way
                </div>
                <div style={{
                  fontSize: 10, letterSpacing: '0.12em', textTransform: 'uppercase',
                  color: 'var(--color-muted)', marginTop: 3,
                }}>
                  Manifesto Analysis
                </div>
              </div>
              <button
                onClick={() => setSidebarOpen(false)}
                title="Collapse sidebar"
                style={{ background: 'transparent', border: 'none', color: 'var(--color-muted)', cursor: 'pointer', padding: 4 }}
              >
                <ChevronLeft size={14} />
              </button>
            </div>
          </div>

          <nav style={{ flex: 1, padding: '14px 10px', display: 'flex', flexDirection: 'column', gap: 2 }}>
            {navItems.map(({ to, icon: Icon, label }) => (
              <NavLink
                key={to}
                to={to}
                end={to === '/'}
                style={({ isActive }) => ({
                  display: 'flex',
                  alignItems: 'center',
                  gap: 10,
                  padding: '9px 12px',
                  borderRadius: 3,
                  fontSize: 13,
                  fontWeight: isActive ? 500 : 400,
                  color: isActive ? 'var(--color-text)' : 'var(--color-muted)',
                  background: isActive ? 'var(--color-bg)' : 'transparent',
                  borderLeft: isActive ? '2px solid var(--color-accent)' : '2px solid transparent',
                  textDecoration: 'none',
                  whiteSpace: 'nowrap',
                  transition: 'all 0.15s',
                })}
              >
                <Icon size={14} strokeWidth={1.75} />
                {label}
              </NavLink>
            ))}
          </nav>

          <div style={{ padding: '14px 16px', borderTop: '1px solid var(--color-border)' }}>
            <button
              onClick={() => setDark(d => !d)}
              className="btn-ghost"
              style={{ width: '100%', justifyContent: 'flex-start', padding: '7px 8px', whiteSpace: 'nowrap' }}
            >
              {dark ? <Sun size={13} /> : <Moon size={13} />}
              {dark ? 'Light Mode' : 'Dark Mode'}
            </button>
          </div>
        </aside>

        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', minWidth: 0 }}>
          <header style={{
            minHeight: 54,
            background: 'var(--color-surface)',
            borderBottom: '1px solid var(--color-border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: '8px 16px',
            gap: 12,
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
              {!sidebarOpen && (
                <button
                  onClick={() => setSidebarOpen(true)}
                  style={{ background: 'transparent', border: 'none', color: 'var(--color-muted)', cursor: 'pointer', padding: 4, display: 'flex', alignItems: 'center' }}
                  title="Open sidebar"
                >
                  <Menu size={16} />
                </button>
              )}
              <span className="flex items-center gap-2 text-xs tracking-widest uppercase" style={{ color: 'var(--color-muted)' }}>
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 inline-block" />
                Indian Lok Sabha Manifestos · 2009–2024
              </span>
            </div>

            <span style={{
              fontSize: 11, letterSpacing: '0.08em', textTransform: 'uppercase',
              color: 'var(--color-muted)', padding: '4px 10px',
              border: '1px solid var(--color-border)', borderRadius: 2,
            }}>
              BJP &amp; INC Corpus
            </span>
          </header>

          <main style={{ flex: 1, overflow: 'auto', padding: 'max(16px, 4%)', paddingTop: 'max(24px, 5%)' }}>
            <Routes>
              <Route path="/"            element={<OverviewPage />} />
              <Route path="/dataset"     element={<DatasetPage />} />
              <Route path="/coverage"    element={<CoveragePage />} />
              <Route path="/pledges"     element={<PledgeAnalysisPage />} />
              <Route path="/models"      element={<ModelPerformancePage />} />
              <Route path="/retrieval"   element={<RetrievalEvalPage />} />
              <Route path="/methodology" element={<MethodologyPage />} />
            </Routes>
          </main>
        </div>
      </div>
    </BrowserRouter>
  )
}
