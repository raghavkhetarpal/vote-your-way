import { useEffect, useState } from 'react'

let cachedData = null
let inflightPromise = null

export function useDashboardData() {
  const [data, setData] = useState(cachedData)
  const [loading, setLoading] = useState(!cachedData)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (cachedData) return
    let active = true
    if (!inflightPromise) {
      inflightPromise = fetch('/data/dashboard.json')
        .then(res => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`)
          return res.json()
        })
        .then(json => {
          cachedData = json
          return json
        })
    }
    inflightPromise
      .then(json => {
        if (active) {
          setData(json)
          setLoading(false)
        }
      })
      .catch(err => {
        if (active) {
          setError(err.message || 'Failed to load static dashboard snapshot.')
          setLoading(false)
        }
      })
    return () => {
      active = false
    }
  }, [])

  return { data, loading, error }
}
