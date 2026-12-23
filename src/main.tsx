import { createRoot } from 'react-dom/client'
import { App } from './ui/App'
import './ui/styles.css'
import { startLogging } from './log'
import { startActionTracking } from './ui/lastAction'

startLogging()
startActionTracking()

createRoot(document.getElementById('root')!).render(<App />)
