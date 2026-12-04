import { useEffect, useState } from "react";
import { BrowserRouter, NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { AuthPage } from "./pages/Auth";
import { ChatPage } from "./pages/Chat";
import { EvalPage } from "./pages/Eval";
import { LibraryPage } from "./pages/Library";
import { ReportPage } from "./pages/Report";
import { getIdToken, signOut } from "./services/auth";

export type ThemeMode = "light" | "dark";

const THEME_STORAGE_KEY = "quickanswer_theme";

function readInitialTheme(): ThemeMode {
  try {
    return localStorage.getItem(THEME_STORAGE_KEY) === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
}

function AppShell() {
  const location = useLocation();
  const [authed, setAuthed] = useState<boolean | null>(null);
  const [theme, setTheme] = useState<ThemeMode>(readInitialTheme);

  useEffect(() => {
    void getIdToken().then((token) => setAuthed(Boolean(token)));
  }, []);

  useEffect(() => {
    if (theme === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage failures
    }
  }, [theme]);

  function toggleTheme() {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }

  function handleSignOut() {
    signOut();
    setAuthed(false);
  }

  if (authed === null) {
    return <div className="container">Loading QuickAnswer...</div>;
  }

  const showTopbar = authed && location.pathname !== "/chat";

  return (
    <div className="app-shell">
      {showTopbar && (
        <header className="topbar no-print">
          <NavLink to="/chat" className="topbar-brand wordmark">
            QuickAnswer
          </NavLink>
          <nav>
            <NavLink to="/chat">Chat</NavLink>
            <NavLink to="/library">Files</NavLink>
            <NavLink to="/report">Report</NavLink>
            <button type="button" className="theme-toggle-btn" onClick={toggleTheme}>
              {theme === "dark" ? "Light" : "Dark"}
            </button>
            <button type="button" className="btn" onClick={handleSignOut}>
              Sign Out
            </button>
          </nav>
        </header>
      )}

      <Routes>
        <Route
          path="/auth"
          element={
            authed ? (
              <Navigate to="/chat" replace />
            ) : (
              <AuthPage onAuthenticated={() => setAuthed(true)} />
            )
          }
        />
        <Route
          path="/library"
          element={authed ? <LibraryPage /> : <Navigate to="/auth" replace />}
        />
        <Route
          path="/chat"
          element={
            authed ? (
              <ChatPage theme={theme} onToggleTheme={toggleTheme} onSignOut={handleSignOut} />
            ) : (
              <Navigate to="/auth" replace />
            )
          }
        />
        <Route
          path="/report"
          element={authed ? <ReportPage /> : <Navigate to="/auth" replace />}
        />
        <Route
          path="/eval"
          element={authed ? <EvalPage /> : <Navigate to="/auth" replace />}
        />
        <Route path="*" element={<Navigate to={authed ? "/chat" : "/auth"} replace />} />
      </Routes>
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <AppShell />
    </BrowserRouter>
  );
}

export default App;
