import type { AuthResponse, UserProfile } from "../types";

const API_BASE = (import.meta.env.VITE_API_URL || import.meta.env.VITE_API_BASE_URL || "").replace(
  /\/+$/,
  ""
);
const TOKEN_KEY = "quickanswer_token";
const REFRESH_KEY = "quickanswer_refresh_token";
const USER_KEY = "quickanswer_user";

let memoryToken: string | null = null;
let memoryRefreshToken: string | null = null;
let inflightRefresh: Promise<string | null> | null = null;

function saveSession(token: string, refreshToken: string, user: UserProfile) {
  memoryToken = token;
  memoryRefreshToken = refreshToken;
  try {
    sessionStorage.setItem(TOKEN_KEY, token);
    sessionStorage.setItem(REFRESH_KEY, refreshToken);
    sessionStorage.setItem(USER_KEY, JSON.stringify(user));
  } catch {
    // Ignore storage errors in restricted environments
  }
}

export function clearSession(): void {
  memoryToken = null;
  memoryRefreshToken = null;
  try {
    sessionStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(REFRESH_KEY);
    sessionStorage.removeItem(USER_KEY);
  } catch {
    // Ignore
  }
}

export async function signUp(email: string, password: string, name = ""): Promise<UserProfile> {
  const res = await fetch(`${API_BASE}/api/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password, name }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || "Sign up failed.");
  }
  const auth = data as AuthResponse;
  saveSession(auth.token, auth.refreshToken, auth.user);
  return auth.user;
}

export async function signIn(email: string, password: string): Promise<UserProfile> {
  const res = await fetch(`${API_BASE}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || "Invalid email or password.");
  }
  const auth = data as AuthResponse;
  saveSession(auth.token, auth.refreshToken, auth.user);
  return auth.user;
}

export function getRefreshToken(): string | null {
  if (memoryRefreshToken) return memoryRefreshToken;
  try {
    const stored = sessionStorage.getItem(REFRESH_KEY);
    if (stored) {
      memoryRefreshToken = stored;
      return stored;
    }
  } catch {
    // Ignore
  }
  return null;
}

export async function refreshAccessToken(): Promise<string | null> {
  if (inflightRefresh) return inflightRefresh;

  const currentRefresh = getRefreshToken();
  if (!currentRefresh) return null;

  inflightRefresh = (async () => {
    try {
      const res = await fetch(`${API_BASE}/api/auth/refresh`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refreshToken: currentRefresh }),
      });
      if (!res.ok) {
        clearSession();
        return null;
      }
      const auth = (await res.json()) as AuthResponse;
      saveSession(auth.token, auth.refreshToken, auth.user);
      return auth.token;
    } catch {
      return null;
    } finally {
      inflightRefresh = null;
    }
  })();

  return inflightRefresh;
}

export function signOut(): void {
  const refresh = getRefreshToken();
  clearSession();
  if (refresh) {
    void fetch(`${API_BASE}/api/auth/logout`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refreshToken: refresh }),
    }).catch(() => {});
  }
}

export function getStoredUser(): UserProfile | null {
  try {
    const raw = sessionStorage.getItem(USER_KEY);
    return raw ? (JSON.parse(raw) as UserProfile) : null;
  } catch {
    return null;
  }
}

export async function getIdToken(): Promise<string | null> {
  if (memoryToken) return memoryToken;
  try {
    const stored = sessionStorage.getItem(TOKEN_KEY);
    if (stored) {
      memoryToken = stored;
      return stored;
    }
  } catch {
    // Ignore
  }
  return null;
}
