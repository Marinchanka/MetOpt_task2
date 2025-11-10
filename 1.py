"""
Метод Пиявского (метод ломаных) для поиска глобального минимума функции на заданном отрезке.

Программа ищет глобальный минимум одномерной функции, используя метод Пиявского.
Строится ломаная, ограничивающая функцию снизу, и итерационно уточняется точка минимума.
Выводится график функции, вспомогательная ломаная, исследованные точки, найденный минимум, а также
значения: аргумент минимума, значение функции, количество итераций и время работы алгоритма.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from collections import namedtuple


# Вспомогательные функции

def make_function_from_string(s: str):
    """
    Принимает строку с выражением функции, например:
        "f(x) = x + sin(3.14159*x)"
        или просто "x + sin(3.14159*x)"
    Возвращает вычислимую функцию f(x).
    """
    s = s.strip()
    if s.startswith("f("):
        if '=' in s:
            s = s.split('=', 1)[1].strip()

    allowed = {name: getattr(np, name) for name in dir(np) if not name.startswith("_")}
    allowed['np'] = np

    def f(x):
        local = {'x': x}
        return eval(s, {"__builtins__": None}, {**allowed, **local})

    return f, s


def estimate_L(f, a, b, samples=1000, safety=1.1):
    """
    Оценка константы Липшица L:
    L ≈ max |f'(x)| на отрезке [a, b]
    """
    xs = np.linspace(a, b, samples)
    ys = f(xs)
    dy = np.diff(ys)
    dx = xs[1] - xs[0]
    deriv = np.concatenate(([dy[0] / dx], dy / dx))
    L_est = float(np.max(np.abs(deriv)))
    return L_est * safety if L_est > 0 else 1.0


# Метод Пиявского

def piyavskii_method(f, a, b, eps=0.01, L=None, max_iters=1000, verbose=True):
    """
    Реализация метода Пиявского.
    На каждой итерации:
      - строится ломаная, ограничивающая f(x) снизу;
      - вычисляются точки пересечения прямых (кандидаты на минимум);
      - добавляются новые точки, пока не достигнута точность eps.
    """
    start_time = time.time()

    # Константа Липшица
    if L is None:
        L = estimate_L(f, a, b, samples=2000, safety=1.1)
        if verbose:
            print(f"[Оценка] Константа Липшица L = {L:.6f}")

    # Начальные точки — концы интервала
    xs = [a, b]
    fs = [float(f(a)), float(f(b))]
    history = [(a, fs[0]), (b, fs[1])]

    def p_value_at(x):
        """Значение нижней ломаной p_n(x) в точке x"""
        return max([fv - L * abs(x - xv) for xv, fv in zip(xs, fs)])

    iterations = 0
    while iterations < max_iters:
        iterations += 1

        # Ищем пересечения соседних прямых — кандидаты на минимум
        candidates = []
        for i in range(len(xs) - 1):
            xi, xj = xs[i], xs[i + 1]
            fi, fj = fs[i], fs[i + 1]
            u = (fi - fj) / (2 * L) + (xi + xj) / 2 # формула пересечения
            if xi < u < xj:
                p_u = p_value_at(u)
                candidates.append((p_u, u))

        # Если кандидатов нет (обычно такого не бывает) — берём середину самого длинного интервала
        if not candidates:
            intervals = [(xs[i + 1] - xs[i], (xs[i] + xs[i + 1]) / 2) for i in range(len(xs) - 1)]
            intervals.sort(reverse=True)
            _, u = intervals[0]
            p_u = p_value_at(u)
        else:
            # Ищем минимальное значение p_n(x)
            p_u, u = min(candidates, key=lambda t: t[0])

        fu = float(f(u))
        history.append((u, fu))

        # Проверка точности — разница между f(u) и нижней оценкой
        if fu - p_u < eps:
            xs.append(u)
            fs.append(fu)
            break

        # Добавляем точку в список с сортировкой
        pos = np.searchsorted(xs, u)
        xs.insert(pos, u)
        fs.insert(pos, fu)

    # Результаты
    total_time = time.time() - start_time
    idx = int(np.argmin(fs))
    Result = namedtuple("Result", ["x_best", "f_best", "iterations", "time", "history", "L"])
    return Result(xs[idx], fs[idx], iterations, total_time, history, L)


# Визуализация

def plot_results(f, a, b, result, title=""):
    """
    Отрисовка исходной функции, ломаной и найденного минимума.
    """
    xs = np.linspace(a, b, 2000)
    ys = f(xs)

    plt.figure(figsize=(10, 6))
    plt.plot(xs, ys, label="f(x)")

    # Ломаная p_n(x)
    L = result.L
    history = result.history
    verts_x = [x for x, _ in history]
    verts_f = [y for _, y in history]
    p_vals = np.full_like(xs, -np.inf)
    for xv, fv in zip(verts_x, verts_f):
        p_vals = np.maximum(p_vals, fv - L * np.abs(xs - xv))

    plt.plot(xs, p_vals, '--', label="p_n(x) (нижняя оценка)")
    plt.scatter(verts_x, verts_f, c='red', s=20, label="исследованные точки")
    plt.scatter(result.x_best, result.f_best, c='black', marker='x', s=100,
                label=f"минимум ({result.x_best:.4f}, {result.f_best:.4f})")

    plt.title(title or "Метод Пиявского — поиск глобального минимума")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True)
    plt.show()


# Тестовая функция

def rastrigin_1d(x):
    """Функция Растригина (имеет много локальных минимумов)"""
    return 10 + x ** 2 - 10 * np.cos(2 * np.pi * x)


# Запуск программы

if __name__ == "__main__":
    # Пример 1: Функция Растригина
    print("Тест 1: Функция Растригина")
    a, b, eps = -5.12, 5.12, 0.01
    res = piyavskii_method(rastrigin_1d, a, b, eps=eps, verbose=True)
    print(f"Результат: x* = {res.x_best:.6f}, f(x*) = {res.f_best:.6f}")
    print(f"Итераций: {res.iterations}, Время: {res.time:.4f} сек, L={res.L:.3f}")
    plot_results(rastrigin_1d, a, b, res, "Функция Растригина")

    # Пример 2: Пользовательская функция
    print("\nТест 2: f(x) = x + sin(3.14159*x)")
    f_str = "x + sin(3.14159*x)"
    f_parsed, expr = make_function_from_string(f_str)
    a, b = -2.0, 2.0
    res2 = piyavskii_method(f_parsed, a, b, eps=0.01, verbose=True)
    print(f"Результат: x* = {res2.x_best:.6f}, f(x*) = {res2.f_best:.6f}")
    print(f"Итераций: {res2.iterations}, Время: {res2.time:.4f} сек, L={res2.L:.3f}")
    plot_results(f_parsed, a, b, res2, "Функция x + sin(πx)")

