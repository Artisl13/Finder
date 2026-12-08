# -*- coding: utf-8 -*-
"""
Обработка данных расчетов радиационной защиты (finder).
Версия 2.0.11.
Исправления:
- Устранено переопределение метода tk.Tk.grid_size (переименовано в grid_size_var).
- Исправлены предупреждения Pylance об импортах Matplotlib (Figure, Rectangle, NavigationToolbar2Tk).
- Добавлена безопасная проверка на None для stage3_x_grid.
- Оптимизирована частота вызова progress_callback на Этапе 3.
- НОВОЕ: добавлена опция "Отображать график" (по умолчанию отключена) на Этапах 2 и 4.
"""
import os
import sys
import re
import json
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # type: ignore

plt.rcParams['font.family'] = 'Segoe UI'
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    try:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        BASE_DIR = os.getcwd()

SETTINGS_FILENAME = "finder_settings.json"
SETTINGS_PATH = os.path.join(BASE_DIR, SETTINGS_FILENAME)


def load_settings():
    if os.path.isfile(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_settings(data):
    try:
        with open(SETTINGS_PATH, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Ошибка сохранения настроек: {e}")


def detect_encoding(filepath):
    encodings = ['utf-8', 'cp1251', 'koi8-r', 'latin-1']
    for enc in encodings:
        try:
            with open(filepath, 'r', encoding=enc) as f:
                f.read()
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    return 'utf-8'


def parse_header(filepath):
    encoding = detect_encoding(filepath)
    with open(filepath, 'r', encoding=encoding) as f:
        lines = f.readlines()
    n_cols = int(lines[1].strip().split()[0])
    col_names = []
    for i in range(2, 2 + n_cols):
        name = lines[i].strip()
        col_names.append(name)
    return n_cols, col_names


def load_data(filepath, n_cols):
    encoding = detect_encoding(filepath)
    with open(filepath, 'r', encoding=encoding) as f:
        lines = f.readlines()
    header_lines = 2 + n_cols
    data_lines = lines[header_lines:]
    rows = []
    for line in data_lines:
        line = line.strip()
        if not line:
            continue
        if '//' in line:
            line = line.split('//')[0].strip()
        if not line:
            continue
        parts = line.split()
        parts = [p.replace(',', '.') for p in parts]
        try:
            row = [float(x) for x in parts[:n_cols]]
            if len(row) == n_cols:
                rows.append(row)
        except ValueError:
            continue
    return np.array(rows) if rows else np.empty((0, n_cols))


def transform_array(prob, values):
    prob = np.asarray(prob, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind='stable')
    values_sorted = values[order]
    prob_sorted = prob[order]
    prob_cum = np.cumsum(prob_sorted[::-1])[::-1]
    return values_sorted, prob_cum


def load_stage1_file(filepath, progress_callback=None):
    curves = {}
    current_dir = None
    x_data = []
    y_data = []
    line_count = 0
    GIL_RELEASE_INTERVAL = 10000
    PROGRESS_CALLBACK_INTERVAL = 50000  # Вызываем callback реже для ускорения
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line_count += 1
            if line_count % GIL_RELEASE_INTERVAL == 0:
                time.sleep(0)
            if progress_callback and line_count % PROGRESS_CALLBACK_INTERVAL == 0:
                progress_callback(line_count, current_dir)
            line = line.strip()
            if line.startswith('# DIR:'):
                if current_dir and x_data:
                    curves[current_dir] = (np.array(x_data), np.array(y_data))
                current_dir = line[6:].strip()
                x_data = []
                y_data = []
            elif line.startswith('#'):
                continue
            elif line and current_dir:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        x_data.append(float(parts[0]))
                        y_data.append(float(parts[1]))
                    except ValueError:
                        continue
    if current_dir and x_data:
        curves[current_dir] = (np.array(x_data), np.array(y_data))
    return curves


def save_curves_to_dat(filepath, curves, header_lines=None):
    with open(filepath, 'w', encoding='utf-8') as f:
        if header_lines:
            for hl in header_lines:
                f.write(hl + '\n')
        else:
            f.write(f"# CURVES_COUNT: {len(curves)}\n")
        for dir_name, (x, y) in curves.items():
            f.write(f"# DIR: {dir_name}\n")
            for xi, yi in zip(x, y):
                f.write(f"{xi:.10g} {yi:.10g}\n")


def load_stage2_csv(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        header = f.readline()
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(';')
            row = []
            for p in parts:
                p = p.strip().replace(',', '.')
                if not p:
                    row.append(np.nan)
                else:
                    try:
                        row.append(float(p))
                    except ValueError:
                        row.append(np.nan)
            data.append(row)
    if not data:
        return None
    arr = np.array(data)
    return (arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5])


def write_csv(path, column_names, data):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        f.write(';'.join(column_names) + '\n')
        for row in data:
            cells = []
            for v in row:
                if isinstance(v, float) and np.isnan(v):
                    cells.append('')
                else:
                    cells.append(format(v, '.10g').replace('.', ','))
            f.write(';'.join(cells) + '\n')


def compute_trim_stats(values, k):
    arr = np.asarray(values, dtype=float)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    sorted_arr = np.sort(valid)
    v_min = sorted_arr[0]
    v_max = sorted_arr[-1]
    n = sorted_arr.size
    trim_count = int(np.floor(n * (1.0 - k) / 2.0))
    if trim_count > 0 and n - 2 * trim_count > 0:
        trimmed = sorted_arr[trim_count:n - trim_count]
        v_min_trim = trimmed[0]
        v_max_trim = trimmed[-1]
        v_mean_trim = np.mean(trimmed)
    else:
        v_min_trim = v_min
        v_max_trim = v_max
        v_mean_trim = np.mean(sorted_arr)
    return (v_min, v_min_trim, v_mean_trim, v_max_trim, v_max)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Обработка данных радиационной защиты (v2.0.11)")
        self.geometry("1300x950")

        self.settings = load_settings()

        self.work_dir = tk.StringVar(value=self.settings.get("work_dir", ""))
        self.file_type = tk.StringVar(value=self.settings.get("file_type", "DF71.dat"))
        self.func_name = tk.StringVar(value=self.settings.get("func_name", ""))
        self.trim_coeff = tk.StringVar(value=self.settings.get("trim_coeff", "0.9"))
        self.step_x = tk.StringVar(value=self.settings.get("step_x", "1"))
        self.step_y = tk.StringVar(value=self.settings.get("step_y", "1"))
        self.log_x = tk.BooleanVar(value=self.settings.get("log_x", False))
        self.log_y = tk.BooleanVar(value=self.settings.get("log_y", False))
        self.grid_type = tk.StringVar(value=self.settings.get("grid_type", "uniform"))

        # ИСПРАВЛЕНИЕ: переименовано, чтобы не конфликтовать с методом tk.Tk.grid_size
        self.grid_size_var = tk.StringVar(value=self.settings.get("grid_size", "1000"))

        # НОВОЕ: управление отображением графиков (по умолчанию выключено)
        self.stage2_show_plot = tk.BooleanVar(value=self.settings.get("stage2_show_plot", False))
        self.stage4_show_plot = tk.BooleanVar(value=self.settings.get("stage4_show_plot", False))

        self.func_names = []
        self.display_names = []
        self.dirs = []
        self.raw_curves = {}

        self.stage2_curves = {}
        self.stage2_clipped_curves = {}
        self.stage2_x_min_global = 0.0
        self.stage2_x_max_global = 1.0
        self.stage2_y_min_global = 0.0
        self.stage2_y_max_global = 1.0
        self._rubber_band_rect = None
        self._rubber_band_start = None

        self.stage3_adapted_curves = {}
        self.stage3_stat_x = None
        self.stage3_stat_y = None
        self.stage3_x_grid = None
        self.stage3_y_grid = None

        self.stage4_show_raw = tk.BooleanVar(value=True)
        self.stage4_show_stat_x = tk.BooleanVar(value=True)
        self.stage4_show_stat_y = tk.BooleanVar(value=True)
        self.slice_points = []
        self._slice_point_artists = []

        self.processing = False
        self.stage2_processing = False
        self.stage3_processing = False

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.tab1 = ttk.Frame(self.notebook)
        self.tab2 = ttk.Frame(self.notebook)
        self.tab3 = ttk.Frame(self.notebook)
        self.tab4 = ttk.Frame(self.notebook)
        self.tab5 = ttk.Frame(self.notebook)

        self.notebook.add(self.tab1, text="1. Сниферство и агрегация")
        self.notebook.add(self.tab2, text="2. Обрезка по прямоугольнику")
        self.notebook.add(self.tab3, text="3. Адаптация и статистики")
        self.notebook.add(self.tab4, text="4. Визуализация и точки среза")
        self.notebook.add(self.tab5, text="5. Сохранение среза")

        self._build_tab1()
        self._build_tab2()
        self._build_tab3()
        self._build_tab4()
        self._build_tab5()

        self.status = tk.StringVar(value="Готово.")
        ttk.Label(self, textvariable=self.status, relief=tk.SUNKEN, anchor=tk.W).pack(
            fill=tk.X, side=tk.BOTTOM)

    # =========================================================
    # ЭТАП 1
    # =========================================================
    def _build_tab1(self):
        top = ttk.Frame(self.tab1)
        top.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(top, text="Рабочая директория:").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(top, textvariable=self.work_dir, width=70).grid(
            row=0, column=1, columnspan=3, sticky=tk.W, padx=5)
        ttk.Button(top, text="Обзор...", command=self._choose_dir).grid(row=0, column=4, padx=5)

        ttk.Label(top, text="Тип файла:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.file_combo = ttk.Combobox(top, textvariable=self.file_type,
                                       values=["DF71.dat", "DF71Kz_pop1.dat"],
                                       state="readonly", width=30)
        self.file_combo.grid(row=1, column=1, sticky=tk.W, padx=5, pady=5)

        ttk.Button(top, text="Сканировать заголовки",
                   command=self._scan_headers).grid(row=1, column=4, padx=5)

        ttk.Label(top, text="Функционал:").grid(row=2, column=0, sticky=tk.W)
        self.func_combo = ttk.Combobox(top, textvariable=self.func_name,
                                       state="readonly", width=50)
        self.func_combo.grid(row=2, column=1, columnspan=3, sticky=tk.W, padx=5)

        self.progress = ttk.Progressbar(top, mode='determinate', length=400)
        self.progress.grid(row=4, column=0, columnspan=5, sticky=tk.W + tk.E, pady=5, padx=5)

        tk.Button(top, text="ЗАГРУЗИТЬ, НОРМАЛИЗОВАТЬ И СОХРАНИТЬ В ФАЙЛ",
                  command=self._stage1_process_and_save,
                  bg="#d4edda", relief="raised",
                  font=("Segoe UI", 10, "bold")).grid(row=3, column=1, columnspan=3, pady=10)

        info = ttk.LabelFrame(self.tab1, text="Подсказка")
        info.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(info, wraplength=1100, justify=tk.LEFT,
                  text="Выберите рабочую директорию, содержащую подпапки с числовыми именами "
                       "(результаты расчётов). В каждой подпапке ищется файл указанного типа "
                       "(например, DF71.dat). После сканирования выберите функционал из списка "
                       "и нажмите кнопку агрегации. На выходе — .dat-файл со всеми кривыми.").pack(
            padx=5, pady=5, anchor=tk.W)

    def _choose_dir(self):
        d = filedialog.askdirectory(title="Выберите рабочую директорию")
        if d:
            self.work_dir.set(d)
            self._sync_settings()

    def _scan_headers(self):
        work = self.work_dir.get().strip()
        if not work or not os.path.isdir(work):
            messagebox.showerror("Ошибка", "Укажите корректную рабочую директорию.")
            return
        subdirs = sorted([name for name in os.listdir(work)
                          if os.path.isdir(os.path.join(work, name)) and re.match(r'^\d+$', name)])
        self.dirs = subdirs
        if not subdirs:
            messagebox.showerror("Ошибка", "Не найдено поддиректорий с числовыми именами.")
            return
        ftype = self.file_type.get()
        first_header = None
        for d in subdirs:
            for target in os.listdir(os.path.join(work, d)):
                target_path = os.path.join(work, d, target)
                if os.path.isdir(target_path):
                    fpath = os.path.join(target_path, ftype)
                    if os.path.isfile(fpath):
                        first_header = fpath
                        break
            if first_header:
                break
        if not first_header:
            messagebox.showerror("Ошибка", f"Файлы типа '{ftype}' не найдены.")
            return
        try:
            n_cols, col_names = parse_header(first_header)
            self.func_names = col_names[1:]
            self.display_names = [name.replace(',', '_') for name in self.func_names]
            self.func_combo['values'] = self.display_names
            if self.func_name.get() in self.func_names:
                idx = self.func_names.index(self.func_name.get())
                self.func_combo.current(idx)
            else:
                self.func_combo.current(0)
            self.status.set(f"Найдено директорий: {len(subdirs)}. Функционалов: {len(self.func_names)}.")
            self._sync_settings()
        except Exception as e:
            messagebox.showerror("Ошибка чтения заголовка", str(e))

    def _stage1_process_and_save(self):
        if self.processing:
            messagebox.showwarning("Внимание", "Обработка уже запущена. Дождитесь завершения.")
            return
        work = self.work_dir.get().strip()
        selection_index = self.func_combo.current()
        if selection_index == -1:
            messagebox.showerror("Ошибка", "Выберите функционал.")
            return
        fname = self.func_names[selection_index]
        ftype = self.file_type.get()
        if not self.dirs or not fname:
            messagebox.showerror("Ошибка", "Сначала выполните сканирование и выберите функционал.")
            return
        self.processing = True
        self.progress['value'] = 0
        self.progress['maximum'] = len(self.dirs)
        self.status.set("Идет загрузка и нормализация данных...")
        thread = threading.Thread(target=self._stage1_worker, args=(work, fname, ftype), daemon=True)
        thread.start()
        self._update_progress()

    def _stage1_worker(self, work, fname, ftype):
        try:
            self.raw_curves.clear()
            first_header = None
            for d in self.dirs:
                for target in os.listdir(os.path.join(work, d)):
                    target_path = os.path.join(work, d, target)
                    if os.path.isdir(target_path):
                        fpath = os.path.join(target_path, ftype)
                        if os.path.isfile(fpath):
                            first_header = fpath
                            break
                if first_header:
                    break
            _, col_names = parse_header(first_header)
            col_idx = col_names.index(fname)
            for i, d in enumerate(self.dirs):
                fpath = None
                for target in os.listdir(os.path.join(work, d)):
                    target_path = os.path.join(work, d, target)
                    if os.path.isdir(target_path):
                        candidate = os.path.join(target_path, ftype)
                        if os.path.isfile(candidate):
                            fpath = candidate
                            break
                if not fpath:
                    continue
                data = load_data(fpath, len(col_names))
                if data.size == 0:
                    continue
                prob = data[:, 0]
                values = data[:, col_idx]
                vs, pc = transform_array(prob, values)
                self.raw_curves[d] = (vs, pc)
                self.after(0, self._set_progress_value, i + 1)
            if not self.raw_curves:
                self.after(0, messagebox.showwarning, "Внимание", "Не удалось загрузить данные.")
                self.after(0, self._processing_finished)
                return
            out_path = os.path.join(BASE_DIR, f"{fname}.dat")
            with open(out_path, 'w', encoding='utf-8') as f:
                f.write(f"# FUNCTIONAL: {fname}\n")
                f.write(f"# CURVES_COUNT: {len(self.raw_curves)}\n")
                for dir_name, (x, y) in self.raw_curves.items():
                    f.write(f"# DIR: {dir_name}\n")
                    for xi, yi in zip(x, y):
                        f.write(f"{xi:.10g} {yi:.10g}\n")
            self.raw_curves.clear()
            self.after(0, self._processing_finished, out_path)
        except Exception as e:
            self.after(0, messagebox.showerror, "Ошибка", str(e))
            self.after(0, self._processing_finished)

    def _set_progress_value(self, value):
        self.progress['value'] = value

    def _update_progress(self):
        if self.processing:
            self.update_idletasks()
            self.after(100, self._update_progress)

    def _processing_finished(self, out_path=None):
        self.processing = False
        if out_path:
            self.stage2_file.set(out_path)
            self.status.set(f"Этап 1 завершен. Файл сохранен: {out_path}.")
            messagebox.showinfo("Этап 1",
                                f"Данные успешно агрегированы и сохранены в:\n{out_path}\n\n"
                                f"Переходите ко второму этапу (обрезка по прямоугольнику).")
        self._sync_settings()

    # =========================================================
    # ЭТАП 2 — Обрезка по прямоугольнику
    # =========================================================
    def _build_tab2(self):
        top = ttk.Frame(self.tab2)
        top.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(top, text="Файл данных (из Этапа 1):").grid(row=0, column=0, sticky=tk.W)
        self.stage2_file = tk.StringVar()
        ttk.Entry(top, textvariable=self.stage2_file, width=60).grid(row=0, column=1, padx=5)
        ttk.Button(top, text="Обзор...", command=self._stage2_choose_file).grid(row=0, column=2, padx=5)

        tk.Button(top, text="ЗАГРУЗИТЬ И ПОКАЗАТЬ ГРАНИЦЫ",
                  command=self._stage2_load_and_show,
                  bg="#d4edda", relief="raised",
                  font=("Segoe UI", 9, "bold")).grid(row=0, column=3, padx=10)

        # НОВОЕ: чекбокс отображения графика
        ttk.Checkbutton(top, text="Отображать график",
                        variable=self.stage2_show_plot,
                        command=self._stage2_toggle_plot).grid(row=0, column=4, padx=10)

        bounds_frame = ttk.LabelFrame(self.tab2, text="Границы прямоугольника обрезки")
        bounds_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(bounds_frame, text="X слева:").grid(row=0, column=0, padx=5, pady=2)
        self.stage2_x_left = tk.StringVar()
        ttk.Entry(bounds_frame, textvariable=self.stage2_x_left, width=15).grid(row=0, column=1, padx=5)

        ttk.Label(bounds_frame, text="X справа:").grid(row=0, column=2, padx=5, pady=2)
        self.stage2_x_right = tk.StringVar()
        ttk.Entry(bounds_frame, textvariable=self.stage2_x_right, width=15).grid(row=0, column=3, padx=5)

        ttk.Label(bounds_frame, text="Y снизу:").grid(row=0, column=4, padx=5, pady=2)
        self.stage2_y_bottom = tk.StringVar()
        ttk.Entry(bounds_frame, textvariable=self.stage2_y_bottom, width=15).grid(row=0, column=5, padx=5)

        ttk.Label(bounds_frame, text="Y сверху:").grid(row=0, column=6, padx=5, pady=2)
        self.stage2_y_top = tk.StringVar()
        ttk.Entry(bounds_frame, textvariable=self.stage2_y_top, width=15).grid(row=0, column=7, padx=5)

        tk.Button(bounds_frame, text="ПРИМЕНИТЬ ОБРЕЗКУ И СОХРАНИТЬ",
                  command=self._stage2_apply_clip,
                  bg="#cce5ff", relief="raised",
                  font=("Segoe UI", 9, "bold")).grid(row=0, column=8, padx=10)

        self.lbl_stage2_status = ttk.Label(self.tab2,
                                           text="Статус: выберите файл и нажмите 'Загрузить'",
                                           foreground="blue")
        self.lbl_stage2_status.pack(fill=tk.X, padx=5, pady=2)

        # ИСПРАВЛЕНИЕ: используем plt.figure вместо plt.Figure
        self.fig2 = plt.figure(figsize=(11, 5), dpi=100)
        self.ax2 = self.fig2.add_subplot(111)
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=self.tab2)
        self.canvas2.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        toolbar2 = NavigationToolbar2Tk(self.canvas2, self.canvas2.get_tk_widget())
        toolbar2.update()

        self.canvas2.mpl_connect('button_press_event', self._stage2_on_press)
        self.canvas2.mpl_connect('button_release_event', self._stage2_on_release)
        self.canvas2.mpl_connect('motion_notify_event', self._stage2_on_motion)

        self.ax2.text(0.5, 0.5,
                      "Этап 2: Загрузите .dat-файл Этапа 1.\n"
                      "Выделите прямоугольник мышью или введите границы вручную.",
                      ha='center', va='center', fontsize=12, color='gray')
        self.ax2.set_xticks([])
        self.ax2.set_yticks([])
        self.canvas2.draw()

        # НОВОЕ: применить начальное состояние видимости графика
        if not self.stage2_show_plot.get():
            self.canvas2.get_tk_widget().pack_forget()

        info = ttk.LabelFrame(self.tab2, text="Подсказка")
        info.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(info, wraplength=1100, justify=tk.LEFT,
                  text="Выберите .dat-файл, полученный на Этапе 1. Будут показаны 4 линии-границы "
                       "глобальных экстремумов (X_max и Y_min выделены особо). Задайте прямоугольник "
                       "обрезки: выделите мышью на графике или введите числа. Кривые обрезаются "
                       "двумерно: сохраняются только точки, попавшие внутрь прямоугольника. "
                       "Результат — файл <исходное>_clipped.dat.").pack(padx=5, pady=5, anchor=tk.W)

    def _stage2_choose_file(self):
        path = filedialog.askopenfilename(
            initialdir=BASE_DIR,
            title="Выберите .dat файл из Этапа 1 (агрегированные кривые)",
            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")])
        if path:
            self.stage2_file.set(path)

    def _stage2_toggle_plot(self):
        """Показать/скрыть область графика на Этапе 2."""
        if self.stage2_show_plot.get():
            self.canvas2.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            self.canvas2.draw()
        else:
            self.canvas2.get_tk_widget().pack_forget()
        self._sync_settings()

    def _stage2_load_and_show(self):
        path = self.stage2_file.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showerror("Ошибка", "Укажите корректный .dat-файл из Этапа 1.")
            return
        self.lbl_stage2_status.config(text="Загрузка данных...", foreground="orange")
        self.update_idletasks()
        try:
            self.stage2_curves = load_stage1_file(path)
            if not self.stage2_curves:
                messagebox.showerror("Ошибка", "Не удалось загрузить кривые из файла.")
                self.lbl_stage2_status.config(text="Ошибка загрузки", foreground="red")
                return
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            self.lbl_stage2_status.config(text="Ошибка загрузки", foreground="red")
            return

        x_mins, x_maxs, y_mins, y_maxs = [], [], [], []
        for vs, pc in self.stage2_curves.values():
            if vs.size > 0:
                x_mins.append(vs.min())
                x_maxs.append(vs.max())
            if pc.size > 0:
                y_mins.append(pc.min())
                y_maxs.append(pc.max())
        if not x_mins:
            messagebox.showerror("Ошибка", "Все кривые пустые.")
            return

        self.stage2_x_min_global = float(min(x_mins))
        self.stage2_x_max_global = float(max(x_maxs))
        self.stage2_y_min_global = float(min(y_mins))
        self.stage2_y_max_global = float(max(y_maxs))

        self.stage2_x_left.set(f"{self.stage2_x_min_global:.6g}")
        self.stage2_x_right.set(f"{self.stage2_x_max_global:.6g}")
        self.stage2_y_bottom.set(f"{self.stage2_y_min_global:.6g}")
        self.stage2_y_top.set(f"{self.stage2_y_max_global:.6g}")

        self._stage2_draw_bounds()

        self.lbl_stage2_status.config(
            text=f"Загружено кривых: {len(self.stage2_curves)}. "
                 f"Глобальные границы: X[{self.stage2_x_min_global:.3g}, {self.stage2_x_max_global:.3g}], "
                 f"Y[{self.stage2_y_min_global:.3g}, {self.stage2_y_max_global:.3g}]",
            foreground="green")
        self.status.set("Загружено, выберите что отображать")

    def _stage2_draw_bounds(self):
        self.ax2.clear()
        for vs, pc in self.stage2_curves.values():
            self.ax2.plot(vs, pc, color='dodgerblue', alpha=0.25, linewidth=0.6, rasterized=True)

        x_min_g = self.stage2_x_min_global
        x_max_g = self.stage2_x_max_global
        y_min_g = self.stage2_y_min_global
        y_max_g = self.stage2_y_max_global

        self.ax2.axvline(x_min_g, color='gray', linestyle='-', linewidth=1.2,
                         label=f'X_min = {x_min_g:.4g}')
        self.ax2.axvline(x_max_g, color='red', linestyle='--', linewidth=2.0,
                         label=f'X_max = {x_max_g:.4g}')
        self.ax2.axhline(y_max_g, color='gray', linestyle='-', linewidth=1.2,
                         label=f'Y_max = {y_max_g:.4g}')
        self.ax2.axhline(y_min_g, color='blue', linestyle='--', linewidth=2.0,
                         label=f'Y_min = {y_min_g:.4g}')

        self.ax2.set_xlabel("Значение (X)")
        self.ax2.set_ylabel("Вероятность (Y)")
        self.ax2.set_title("Этап 2: Глобальные границы кривых")
        self.ax2.grid(True, which='both', ls=':', alpha=0.5)
        self.ax2.legend(loc='best', fontsize='small')
        self.fig2.tight_layout()
        self.canvas2.draw()

    def _stage2_on_press(self, event):
        if event.button != 1 or event.inaxes != self.ax2:
            return
        self._rubber_band_start = (event.xdata, event.ydata)
        if self._rubber_band_rect is not None:
            try:
                self._rubber_band_rect.remove()
            except Exception:
                pass
            self._rubber_band_rect = None

    def _stage2_on_motion(self, event):
        if self._rubber_band_start is None or event.inaxes != self.ax2:
            return
        if event.xdata is None or event.ydata is None:
            return
        x0, y0 = self._rubber_band_start
        x1, y1 = event.xdata, event.ydata
        if self._rubber_band_rect is not None:
            try:
                self._rubber_band_rect.remove()
            except Exception:
                pass
        w = x1 - x0
        h = y1 - y0
        # ИСПРАВЛЕНИЕ: используем импортированный Rectangle вместо plt.Rectangle
        self._rubber_band_rect = self.ax2.add_patch(
            Rectangle((x0, y0), w, h, linewidth=1.5,
                      edgecolor='magenta', facecolor='none', linestyle='-'))
        self.canvas2.draw_idle()

    def _stage2_on_release(self, event):
        if self._rubber_band_start is None or event.inaxes != self.ax2:
            return
        if event.xdata is None or event.ydata is None:
            self._rubber_band_start = None
            return
        x0, y0 = self._rubber_band_start
        x1, y1 = event.xdata, event.ydata
        x_left = min(x0, x1)
        x_right = max(x0, x1)
        y_bottom = min(y0, y1)
        y_top = max(y0, y1)
        self.stage2_x_left.set(f"{x_left:.6g}")
        self.stage2_x_right.set(f"{x_right:.6g}")
        self.stage2_y_bottom.set(f"{y_bottom:.6g}")
        self.stage2_y_top.set(f"{y_top:.6g}")
        self._rubber_band_start = None
        if self._rubber_band_rect is not None:
            try:
                self._rubber_band_rect.remove()
            except Exception:
                pass
            self._rubber_band_rect = None
        self.canvas2.draw_idle()

    def _stage2_apply_clip(self):
        if not self.stage2_curves:
            messagebox.showerror("Ошибка", "Сначала загрузите файл и покажите границы.")
            return
        try:
            x_left = float(self.stage2_x_left.get().strip().replace(',', '.'))
            x_right = float(self.stage2_x_right.get().strip().replace(',', '.'))
            y_bottom = float(self.stage2_y_bottom.get().strip().replace(',', '.'))
            y_top = float(self.stage2_y_top.get().strip().replace(',', '.'))
        except ValueError:
            messagebox.showerror("Ошибка", "Введите корректные числовые значения границ.")
            return
        if x_left >= x_right or y_bottom >= y_top:
            messagebox.showerror("Ошибка", "Левая граница должна быть меньше правой, "
                                           "нижняя — меньше верхней.")
            return

        clipped = {}
        for name, (x, y) in self.stage2_curves.items():
            mask = (x >= x_left) & (x <= x_right) & (y >= y_bottom) & (y <= y_top)
            x_new = x[mask]
            y_new = y[mask]
            if x_new.size == 0:
                continue
            clipped[name] = (x_new, y_new)

        self.stage2_clipped_curves = clipped
        if not clipped:
            messagebox.showwarning("Внимание",
                                   "Ни одна точка не попала в заданный прямоугольник. "
                                   "Файл не будет сохранён.")
            self.lbl_stage2_status.config(text="Обрезка: 0 кривых (ничего не попало)",
                                          foreground="red")
            return

        src_path = self.stage2_file.get().strip()
        base = os.path.splitext(os.path.basename(src_path))[0]
        out_path = os.path.join(BASE_DIR, f"{base}_clipped.dat")
        try:
            save_curves_to_dat(out_path, clipped,
                               header_lines=[f"# SOURCE: {os.path.basename(src_path)}",
                                             f"# CLIP_RECT: X[{x_left},{x_right}] Y[{y_bottom},{y_top}]",
                                             f"# CURVES_COUNT: {len(clipped)}"])
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))
            return

        self.stage3_file.set(out_path)
        self.stage4_file.set(out_path)
        self.lbl_stage2_status.config(
            text=f"Обрезка выполнена. Кривых: {len(clipped)}. Сохранено: {os.path.basename(out_path)}",
            foreground="green")
        self.status.set(f"Этап 2 завершён: {len(clipped)} кривых → {os.path.basename(out_path)}")
        messagebox.showinfo("Этап 2",
                            f"Обрезка выполнена.\n"
                            f"Кривых после обрезки: {len(clipped)}\n"
                            f"Файл: {out_path}\n\n"
                            f"Переходите к Этапу 3 (адаптация и статистики).")

    # =========================================================
    # ЭТАП 3 — Адаптация и статистики
    # =========================================================
    def _build_tab3(self):
        top = ttk.Frame(self.tab3)
        top.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(top, text="Файл данных (из Этапа 2):").grid(row=0, column=0, sticky=tk.W)
        self.stage3_file = tk.StringVar()
        ttk.Entry(top, textvariable=self.stage3_file, width=60).grid(row=0, column=1, padx=5)
        ttk.Button(top, text="Обзор...", command=self._stage3_choose_file).grid(row=0, column=2, padx=5)

        ttk.Label(top, text="Коэфф. отсева (0..1):").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Entry(top, textvariable=self.trim_coeff, width=10).grid(row=1, column=1, sticky=tk.W, padx=5)

        ttk.Label(top, text="Тип сетки:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.grid_type_combo = ttk.Combobox(top, textvariable=self.grid_type,
                                            values=["uniform", "log"],
                                            state="readonly", width=15)
        self.grid_type_combo.grid(row=2, column=1, sticky=tk.W, padx=5)

        ttk.Label(top, text="Размер сетки (точек):").grid(row=3, column=0, sticky=tk.W, pady=5)
        # ИСПРАВЛЕНИЕ: используем grid_size_var
        ttk.Entry(top, textvariable=self.grid_size_var, width=10).grid(row=3, column=1, sticky=tk.W, padx=5)

        self.progress3 = ttk.Progressbar(top, mode='determinate', length=400)
        self.progress3.grid(row=5, column=0, columnspan=3, sticky=tk.W + tk.E, pady=5, padx=5)

        btn_frame = ttk.Frame(top)
        btn_frame.grid(row=4, column=0, columnspan=3, pady=10, sticky=tk.W)
        tk.Button(btn_frame, text="АДАПТИРОВАТЬ И РАССЧИТАТЬ СТАТИСТИКИ",
                  command=self._stage3_process,
                  bg="#d4edda", relief="raised",
                  font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=5)

        self.lbl_stage3_status = ttk.Label(self.tab3,
                                           text="Статус: выберите файл и запустите адаптацию",
                                           foreground="blue")
        self.lbl_stage3_status.pack(fill=tk.X, padx=5, pady=2)

        self.lbl_stat_x_status = ttk.Label(self.tab3, text="Статистика по X: не рассчитана",
                                           foreground="gray")
        self.lbl_stat_x_status.pack(fill=tk.X, padx=5)

        self.lbl_stat_y_status = ttk.Label(self.tab3, text="Статистика по Y: не рассчитана",
                                           foreground="gray")
        self.lbl_stat_y_status.pack(fill=tk.X, padx=5)

        log_frame = ttk.LabelFrame(self.tab3, text="Журнал операций Этапа 3")
        log_frame.pack(fill=tk.X, padx=5, pady=5)
        self.txt_stage3_log = tk.Text(log_frame, height=5, wrap=tk.WORD, state=tk.DISABLED,
                                      font=("Consolas", 9))
        self.txt_stage3_log.pack(fill=tk.X, padx=5, pady=5)

        info = ttk.LabelFrame(self.tab3, text="Подсказка")
        info.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(info, wraplength=1100, justify=tk.LEFT,
                  text="Выберите .dat-файл из Этапа 2 (_clipped.dat). Все кривые будут "
                       "интерполированы на общую сетку по X (равномерную или логарифмическую). "
                       "Сетка строится по АБСОЛЮТНЫМ границам данных из файла. "
                       "Далее рассчитываются статистики по X→Y и Y→X с заданным коэффициентом отсева. "
                       "Результат: _adapted.dat и два CSV со статистиками.").pack(
            padx=5, pady=5, anchor=tk.W)

    def _stage3_choose_file(self):
        path = filedialog.askopenfilename(
            initialdir=BASE_DIR,
            title="Выберите .dat файл из Этапа 2 (обрезанные кривые)",
            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")])
        if path:
            self.stage3_file.set(path)

    def _stage3_log(self, message):
        def _do():
            self.txt_stage3_log.config(state=tk.NORMAL)
            self.txt_stage3_log.insert(tk.END, message + "\n")
            self.txt_stage3_log.see(tk.END)
            self.txt_stage3_log.config(state=tk.DISABLED)
        self.after(0, _do)

    def _stage3_process(self):
        if self.stage3_processing:
            messagebox.showwarning("Внимание", "Расчёт уже запущен.")
            return
        filepath = self.stage3_file.get().strip()
        if not filepath or not os.path.isfile(filepath):
            messagebox.showerror("Ошибка", "Укажите корректный .dat-файл из Этапа 2.")
            return
        try:
            k = float(self.trim_coeff.get().strip())
            if not (0.0 <= k <= 1.0):
                raise ValueError
        except ValueError:
            messagebox.showerror("Ошибка", "Коэффициент отсева должен быть числом от 0 до 1.")
            return
        try:
            # ИСПРАВЛЕНИЕ: используем grid_size_var
            grid_size = int(self.grid_size_var.get().strip())
            if grid_size < 2:
                raise ValueError
        except ValueError:
            messagebox.showerror("Ошибка", "Размер сетки — целое число >= 2.")
            return
        grid_type = self.grid_type.get().strip()
        if grid_type not in ("uniform", "log"):
            messagebox.showerror("Ошибка", "Тип сетки: uniform или log.")
            return

        self.stage3_processing = True
        self.progress3['value'] = 0
        self.lbl_stage3_status.config(text="Запуск адаптации...", foreground="orange")
        self._stage3_log("Запуск адаптации и расчёта статистик...")

        thread = threading.Thread(target=self._stage3_worker,
                                  args=(filepath, k, grid_size, grid_type),
                                  daemon=True)
        thread.start()
        self._update_progress3()

    def _update_progress3(self):
        if self.stage3_processing:
            self.update_idletasks()
            self.after(100, self._update_progress3)

    def _stage3_worker(self, filepath, k, grid_size, grid_type):
        try:
            self._stage3_log("Загрузка данных...")
            curves = load_stage1_file(filepath, progress_callback=self._stage3_load_progress)
            if not curves:
                self.after(0, messagebox.showerror, "Ошибка", "Не удалось загрузить данные.")
                self.after(0, self._stage3_finished, False)
                return
            self._stage3_log(f"Загружено кривых: {len(curves)}")

            keys = sorted(curves.keys())
            N = len(keys)

            x_min_global = min(curves[d][0].min() for d in keys if curves[d][0].size > 0)
            x_max_global = max(curves[d][0].max() for d in keys if curves[d][0].size > 0)
            self._stage3_log(f"Абсолютные границы X: [{x_min_global:.4g}, {x_max_global:.4g}]")

            if grid_type == "log":
                if x_min_global <= 0:
                    self.after(0, messagebox.showerror, "Ошибка",
                               f"Для логарифмической сетки X_min должен быть > 0. "
                               f"У вас X_min = {x_min_global:.4g}. "
                               f"Используйте uniform или обрежьте данные на Этапе 2.")
                    self.after(0, self._stage3_finished, False)
                    return
                x_grid = np.logspace(np.log10(x_min_global), np.log10(x_max_global), grid_size)
            else:
                x_grid = np.linspace(x_min_global, x_max_global, grid_size)
            self.stage3_x_grid = x_grid
            self._stage3_log(f"Сетка X ({grid_type}): {grid_size} точек, "
                             f"[{x_grid[0]:.4g}, {x_grid[-1]:.4g}]")

            self._stage3_log("Интерполяция кривых на общую сетку X...")
            adapted = {}
            y_matrix = np.zeros((N, x_grid.size))
            for i, d in enumerate(keys):
                vs, pc = curves[d]
                y_interp = np.interp(x_grid, vs, pc, left=pc[0], right=pc[-1])
                adapted[d] = (x_grid.copy(), y_interp)
                y_matrix[i, :] = y_interp
                if (i + 1) % max(1, N // 20) == 0 or i == N - 1:
                    self.after(0, self._stage3_update_progress, i + 1, N)

            self.stage3_adapted_curves = adapted
            self._stage3_log(f"Адаптация выполнена: {N} кривых на {x_grid.size} узлах")

            base = os.path.splitext(os.path.basename(filepath))[0]
            adapted_path = os.path.join(BASE_DIR, f"{base}_adapted.dat")
            save_curves_to_dat(adapted_path, adapted,
                               header_lines=[f"# SOURCE: {os.path.basename(filepath)}",
                                             f"# GRID_TYPE: {grid_type}",
                                             f"# GRID_SIZE: {grid_size}",
                                             f"# CURVES_COUNT: {len(adapted)}"])
            self._stage3_log(f"Модифицированный архив: {adapted_path}")

            self._stage3_log("Расчёт статистики X → Y...")
            y_min = np.full(x_grid.size, np.nan)
            y_min_trim = np.full(x_grid.size, np.nan)
            y_mean_trim = np.full(x_grid.size, np.nan)
            y_max_trim = np.full(x_grid.size, np.nan)
            y_max = np.full(x_grid.size, np.nan)
            for j in range(x_grid.size):
                col = y_matrix[:, j]
                v_min, v_min_t, v_mean_t, v_max_t, v_max = compute_trim_stats(col, k)
                y_min[j] = v_min
                y_min_trim[j] = v_min_t
                y_mean_trim[j] = v_mean_t
                y_max_trim[j] = v_max_t
                y_max[j] = v_max
                if (j + 1) % max(1, x_grid.size // 20) == 0 or j == x_grid.size - 1:
                    self.after(0, self._stage3_update_progress, j + 1, x_grid.size)

            stat_x = (x_grid, y_min, y_min_trim, y_mean_trim, y_max_trim, y_max)
            self.stage3_stat_x = stat_x
            out_x = os.path.join(BASE_DIR, f"{base}_mean_X.csv")
            self._save_stat_csv(out_x, stat_x, 'x',
                                ['y_min', 'y_min_trim', 'y_mean_trim', 'y_max_trim', 'y_max'])
            self._stage3_log(f"Статистика X→Y: {out_x}")

            self._stage3_log("Расчёт статистики Y → X...")
            y_min_global = min(curves[d][1].min() for d in keys if curves[d][1].size > 0)
            y_max_global = max(curves[d][1].max() for d in keys if curves[d][1].size > 0)
            y_grid = np.linspace(y_min_global, y_max_global, grid_size)
            self.stage3_y_grid = y_grid
            self._stage3_log(f"Сетка Y (uniform): {grid_size} точек, "
                             f"[{y_grid[0]:.4g}, {y_grid[-1]:.4g}]")

            x_matrix = np.zeros((N, y_grid.size))
            for i, d in enumerate(keys):
                vs_a, pc_a = adapted[d]
                x_matrix[i, :] = np.interp(y_grid, pc_a[::-1], vs_a[::-1],
                                           left=vs_a[-1], right=vs_a[0])

            x_min = np.full(y_grid.size, np.nan)
            x_min_trim = np.full(y_grid.size, np.nan)
            x_mean_trim = np.full(y_grid.size, np.nan)
            x_max_trim = np.full(y_grid.size, np.nan)
            x_max = np.full(y_grid.size, np.nan)
            for j in range(y_grid.size):
                col = x_matrix[:, j]
                v_min, v_min_t, v_mean_t, v_max_t, v_max = compute_trim_stats(col, k)
                x_min[j] = v_min
                x_min_trim[j] = v_min_t
                x_mean_trim[j] = v_mean_t
                x_max_trim[j] = v_max_t
                x_max[j] = v_max
                if (j + 1) % max(1, y_grid.size // 20) == 0 or j == y_grid.size - 1:
                    self.after(0, self._stage3_update_progress, j + 1, y_grid.size)

            stat_y = (y_grid, x_min, x_min_trim, x_mean_trim, x_max_trim, x_max)
            self.stage3_stat_y = stat_y
            out_y = os.path.join(BASE_DIR, f"{base}_mean_Y.csv")
            self._save_stat_csv(out_y, stat_y, 'y',
                                ['x_min', 'x_min_trim', 'x_mean_trim', 'x_max_trim', 'x_max'])
            self._stage3_log(f"Статистика Y→X: {out_y}")

            self.after(0, self.stage4_file.set, adapted_path)
            self.after(0, self._stage3_finished, True)
        except Exception as e:
            import traceback
            self._stage3_log(f"ОШИБКА: {e}\n{traceback.format_exc()}")
            self.after(0, messagebox.showerror, "Ошибка", str(e))
            self.after(0, self._stage3_finished, False)

    def _stage3_load_progress(self, line_count, current_dir):
        def _do():
            self._stage3_log(f"  Загрузка: строка {line_count:,}")
        self.after(0, _do)

    def _stage3_update_progress(self, value, maximum):
        def _do():
            self.progress3['maximum'] = maximum
            self.progress3['value'] = value
        self.after(0, _do)

    def _stage3_finished(self, success):
        self.stage3_processing = False
        if success:
            self.lbl_stat_x_status.config(text="Статистика по X: готова", foreground="green")
            self.lbl_stat_y_status.config(text="Статистика по Y: готова", foreground="green")

            # ИСПРАВЛЕНИЕ: безопасная проверка на None
            grid_size_text = str(self.stage3_x_grid.size) if self.stage3_x_grid is not None else "?"
            self.lbl_stage3_status.config(
                text=f"Адаптация завершена. Кривых: {len(self.stage3_adapted_curves)}. "
                     f"Сетка: {grid_size_text} точек.",
                foreground="green")
            self.status.set("Этап 3 завершён. Переходите к Этапу 4 (визуализация).")
            self._stage3_log("Готово.")
        else:
            self.lbl_stat_x_status.config(text="Статистика по X: ОШИБКА", foreground="red")
            self.lbl_stat_y_status.config(text="Статистика по Y: ОШИБКА", foreground="red")
            self.lbl_stage3_status.config(text="Ошибка на Этапе 3", foreground="red")
        self._sync_settings()

    def _save_stat_csv(self, path, stat_data, grid_name, value_names):
        grid, v_min, v_min_trim, v_mean, v_max_trim, v_max = stat_data
        data = np.column_stack([grid, v_min, v_min_trim, v_mean, v_max_trim, v_max])
        cols = [grid_name] + value_names
        write_csv(path, cols, data)

    # =========================================================
    # ЭТАП 4 — Визуализация и точки среза
    # =========================================================
    def _build_tab4(self):
        top = ttk.Frame(self.tab4)
        top.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(top, text="Файл данных (адаптированные кривые):").grid(row=0, column=0, sticky=tk.W)
        self.stage4_file = tk.StringVar()
        ttk.Entry(top, textvariable=self.stage4_file, width=60).grid(row=0, column=1, padx=5)
        ttk.Button(top, text="Обзор...", command=self._stage4_choose_file).grid(row=0, column=2, padx=5)

        tk.Button(top, text="ЗАГРУЗИТЬ",
                  command=self._stage4_load,
                  bg="#d4edda", relief="raised",
                  font=("Segoe UI", 9, "bold")).grid(row=0, column=3, padx=10)

        chk_frame = ttk.Frame(self.tab4)
        chk_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Checkbutton(chk_frame, text="Показать исходные данные",
                        variable=self.stage4_show_raw,
                        command=self._stage4_redraw).pack(side=tk.LEFT, padx=10)
        ttk.Checkbutton(chk_frame, text="Срезы по X",
                        variable=self.stage4_show_stat_x,
                        command=self._stage4_redraw).pack(side=tk.LEFT, padx=10)
        ttk.Checkbutton(chk_frame, text="Срезы по Y",
                        variable=self.stage4_show_stat_y,
                        command=self._stage4_redraw).pack(side=tk.LEFT, padx=10)
        ttk.Checkbutton(chk_frame, text="Log X",
                        variable=self.log_x,
                        command=self._stage4_apply_log).pack(side=tk.LEFT, padx=10)
        ttk.Checkbutton(chk_frame, text="Log Y",
                        variable=self.log_y,
                        command=self._stage4_apply_log).pack(side=tk.LEFT, padx=10)

        # НОВОЕ: чекбокс отображения графика
        ttk.Checkbutton(chk_frame, text="Отображать график",
                        variable=self.stage4_show_plot,
                        command=self._stage4_toggle_plot).pack(side=tk.LEFT, padx=10)

        self.lbl_stage4_status = ttk.Label(self.tab4,
                                           text="Статус: выберите файл и нажмите 'Загрузить'",
                                           foreground="blue")
        self.lbl_stage4_status.pack(fill=tk.X, padx=5, pady=2)

        points_frame = ttk.LabelFrame(self.tab4, text="Точки среза (клик по графику или ручной ввод)")
        points_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(points_frame, text="X:").grid(row=0, column=0, padx=5, pady=2)
        self.x_entry = ttk.Entry(points_frame, width=15)
        self.x_entry.grid(row=0, column=1, padx=5, pady=2)

        ttk.Label(points_frame, text="Y:").grid(row=0, column=2, padx=5, pady=2)
        self.y_entry = ttk.Entry(points_frame, width=15)
        self.y_entry.grid(row=0, column=3, padx=5, pady=2)

        ttk.Button(points_frame, text="Добавить", command=self._add_point).grid(row=0, column=4, padx=5)
        ttk.Button(points_frame, text="Удалить выбранную",
                   command=self._remove_point).grid(row=0, column=5, padx=5)
        ttk.Button(points_frame, text="Очистить все",
                   command=self._clear_points).grid(row=0, column=6, padx=5)

        self.points_listbox = tk.Listbox(points_frame, height=4, width=60)
        self.points_listbox.grid(row=1, column=0, columnspan=4, padx=5, pady=2, sticky=tk.W)

        # ИСПРАВЛЕНИЕ: используем plt.figure вместо plt.Figure
        self.fig4 = plt.figure(figsize=(11, 6), dpi=100)
        self.ax4 = self.fig4.add_subplot(111)
        self.canvas4 = FigureCanvasTkAgg(self.fig4, master=self.tab4)
        self.canvas4.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        toolbar4 = NavigationToolbar2Tk(self.canvas4, self.canvas4.get_tk_widget())
        toolbar4.update()

        self.canvas4.mpl_connect('button_press_event', self._stage4_on_canvas_click)

        self.ax4.text(0.5, 0.5, "Этап 4: Загрузите адаптированные данные",
                      ha='center', va='center', fontsize=14, color='gray')
        self.ax4.set_xticks([])
        self.ax4.set_yticks([])
        self.canvas4.draw()

        # НОВОЕ: применить начальное состояние видимости графика
        if not self.stage4_show_plot.get():
            self.canvas4.get_tk_widget().pack_forget()

        info = ttk.LabelFrame(self.tab4, text="Подсказка")
        info.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(info, wraplength=1100, justify=tk.LEFT,
                  text="Загружается модифицированный архив (_adapted.dat) и соответствующие CSV "
                       "со статистиками. Галочки управляют отображением: исходные кривые, "
                       "срезы по X (статистики Y при заданном X), срезы по Y (статистики X при "
                       "заданном Y). Добавляйте точки среза кликом или вручную — они используются "
                       "на Этапе 5.").pack(padx=5, pady=5, anchor=tk.W)

    def _stage4_choose_file(self):
        path = filedialog.askopenfilename(
            initialdir=BASE_DIR,
            title="Выберите _adapted.dat из Этапа 3",
            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")])
        if path:
            self.stage4_file.set(path)

    def _stage4_toggle_plot(self):
        """Показать/скрыть область графика на Этапе 4."""
        if self.stage4_show_plot.get():
            self.canvas4.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            self.canvas4.draw()
        else:
            self.canvas4.get_tk_widget().pack_forget()
        self._sync_settings()

    def _stage4_load(self):
        path = self.stage4_file.get().strip()
        if not path or not os.path.isfile(path):
            messagebox.showerror("Ошибка", "Укажите корректный _adapted.dat файл.")
            return
        full_base = os.path.splitext(os.path.basename(path))[0]
        if full_base.endswith("_adapted"):
            original_base = full_base[:-8]
        else:
            original_base = full_base
        dir_of_dat = os.path.dirname(path)
        stat_x_path = os.path.join(dir_of_dat, f"{original_base}_mean_X.csv")
        stat_y_path = os.path.join(dir_of_dat, f"{original_base}_mean_Y.csv")
        has_stat_x = os.path.isfile(stat_x_path)
        has_stat_y = os.path.isfile(stat_y_path)
        if not has_stat_x and not has_stat_y:
            messagebox.showerror("Ошибка",
                                 f"Не найдены файлы статистик для базы '{original_base}'.\n"
                                 f"Искали:\n{stat_x_path}\n{stat_y_path}\n\n"
                                 f"Сначала выполните Этап 3 для этого файла.")
            return
        try:
            self.lbl_stage4_status.config(text="Загрузка данных...", foreground="orange")
            self.update_idletasks()
            self.stage3_adapted_curves = load_stage1_file(path)
            self.stage3_stat_x = load_stage2_csv(stat_x_path) if has_stat_x else None
            self.stage3_stat_y = load_stage2_csv(stat_y_path) if has_stat_y else None
            if not self.stage3_adapted_curves:
                messagebox.showerror("Ошибка", "Не удалось загрузить адаптированные данные.")
                return
            self._stage4_redraw()
            stat_info = []
            if has_stat_x:
                stat_info.append("X→Y")
            if has_stat_y:
                stat_info.append("Y→X")
            self.status.set("Загружено, выберите что отображать")
            self.lbl_stage4_status.config(
                text=f"Загружено: {len(self.stage3_adapted_curves)} кривых. "
                     f"Статистики: {', '.join(stat_info) if stat_info else 'нет'}. "
                     f"Выберите что отображать.",
                foreground="green")
        except Exception as e:
            messagebox.showerror("Ошибка", str(e))
            self.lbl_stage4_status.config(text=f"Ошибка: {e}", foreground="red")

    def _stage4_redraw(self):
        if not self.stage3_adapted_curves:
            return
        self.ax4.clear()
        handles = []
        labels = []

        if self.stage4_show_raw.get():
            all_x = []
            all_y = []
            for d in sorted(self.stage3_adapted_curves.keys()):
                vs, pc = self.stage3_adapted_curves[d]
                all_x.extend(vs.tolist())
                all_y.extend(pc.tolist())
                all_x.append(np.nan)
                all_y.append(np.nan)
            while all_x and np.isnan(all_x[-1]):
                all_x.pop()
                all_y.pop()
            self.ax4.plot(all_x, all_y, color='dodgerblue', alpha=0.3,
                          linewidth=0.8, rasterized=True)
            dummy, = self.ax4.plot([], [], color='dodgerblue', alpha=0.6, linewidth=1.0,
                                   label='Исходные (адаптированные) кривые')
            handles.append(dummy)
            labels.append('Исходные (адаптированные) кривые')

        if self.stage4_show_stat_x.get() and self.stage3_stat_x is not None:
            grid_x, y_min, y_min_trim, y_mean, y_max_trim, y_max = self.stage3_stat_x
            l1, = self.ax4.plot(grid_x, y_max, color='red', linewidth=2.0)
            l2, = self.ax4.plot(grid_x, y_min, color='blue', linewidth=2.0)
            l3, = self.ax4.plot(grid_x, y_max_trim, color='darkorange',
                                linewidth=1.8, linestyle='--')
            l4, = self.ax4.plot(grid_x, y_min_trim, color='green',
                                linewidth=1.8, linestyle='--')
            l5, = self.ax4.plot(grid_x, y_mean, color='purple',
                                linewidth=2.5, linestyle='-.')
            handles.extend([l1, l2, l3, l4, l5])
            labels.extend(['X→Y: Max', 'X→Y: Min', 'X→Y: Max−trim',
                           'X→Y: Min+trim', 'X→Y: Mean'])

        if self.stage4_show_stat_y.get() and self.stage3_stat_y is not None:
            grid_y, x_min, x_min_trim, x_mean, x_max_trim, x_max = self.stage3_stat_y
            l6, = self.ax4.plot(x_max, grid_y, color='red', linewidth=1.5,
                                linestyle=':', rasterized=True)
            l7, = self.ax4.plot(x_min, grid_y, color='blue', linewidth=1.5,
                                linestyle=':', rasterized=True)
            l8, = self.ax4.plot(x_max_trim, grid_y, color='darkorange',
                                linewidth=1.3, linestyle='--', rasterized=True)
            l9, = self.ax4.plot(x_min_trim, grid_y, color='green',
                                linewidth=1.3, linestyle='--', rasterized=True)
            l10, = self.ax4.plot(x_mean, grid_y, color='purple',
                                 linewidth=1.8, linestyle='-.', rasterized=True)
            handles.extend([l6, l7, l8, l9, l10])
            labels.extend(['Y→X: Max', 'Y→X: Min', 'Y→X: Max−trim',
                           'Y→X: Min+trim', 'Y→X: Mean'])

        self.ax4.set_xlabel("Значение")
        self.ax4.set_ylabel("Вероятность")
        self.ax4.set_title("Этап 4: Визуализация")
        self.ax4.grid(True, which='both', ls=':', alpha=0.5)
        if handles:
            self.ax4.legend(handles=handles, labels=labels, fontsize='small', loc='best')

        self.ax4.autoscale(enable=False)
        if self.stage3_adapted_curves:
            all_x_vals = []
            all_y_vals = []
            for vs, pc in self.stage3_adapted_curves.values():
                all_x_vals.extend(vs.tolist())
                all_y_vals.extend(pc.tolist())
            if all_x_vals:
                self.ax4.set_xlim(min(all_x_vals), max(all_x_vals))
            if all_y_vals:
                self.ax4.set_ylim(min(all_y_vals), max(all_y_vals))

        self.fig4.tight_layout()
        self._stage4_apply_log()
        self._stage4_plot_slice_points()
        self.canvas4.draw()

    def _stage4_apply_log(self):
        try:
            self.ax4.set_xscale('log' if self.log_x.get() else 'linear')
            self.ax4.set_yscale('log' if self.log_y.get() else 'linear')
        except Exception:
            pass

    def _stage4_on_canvas_click(self, event):
        if event.button != 1 or event.inaxes != self.ax4:
            return
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        self.slice_points.append((float(x), float(y)))
        self._update_points_listbox()
        self._stage4_plot_slice_points()

    def _add_point(self):
        try:
            x = float(self.x_entry.get().strip().replace(',', '.'))
            y = float(self.y_entry.get().strip().replace(',', '.'))
        except ValueError:
            messagebox.showerror("Ошибка", "Введите корректные числовые значения.")
            return
        self.slice_points.append((x, y))
        self._update_points_listbox()
        self._stage4_plot_slice_points()

    def _remove_point(self):
        sel = self.points_listbox.curselection()
        if not sel:
            messagebox.showwarning("Внимание", "Выберите точку для удаления.")
            return
        idx = sel[0]
        if 0 <= idx < len(self.slice_points):
            self.slice_points.pop(idx)
            self._update_points_listbox()
            self._stage4_plot_slice_points()

    def _clear_points(self):
        if not self.slice_points:
            return
        if messagebox.askyesno("Подтверждение", "Удалить все точки среза?"):
            self.slice_points.clear()
            self._update_points_listbox()
            self._stage4_plot_slice_points()

    def _update_points_listbox(self):
        self.points_listbox.delete(0, tk.END)
        for i, (x, y) in enumerate(self.slice_points):
            self.points_listbox.insert(tk.END, f"#{i + 1}: X={x:.6g}, Y={y:.6g}")

    def _stage4_plot_slice_points(self):
        for artist in self._slice_point_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self._slice_point_artists.clear()
        if not self.slice_points:
            self.canvas4.draw()
            return
        sx = [p[0] for p in self.slice_points]
        sy = [p[1] for p in self.slice_points]
        marker = self.ax4.scatter(sx, sy, color='red', s=60, marker='x', zorder=5)
        self._slice_point_artists.append(marker)
        self.canvas4.draw()

    # =========================================================
    # ЭТАП 5 — Сохранение среза
    # =========================================================
    def _build_tab5(self):
        top = ttk.Frame(self.tab5)
        top.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(top, text="Коэффициент отсева (0..1):").grid(row=0, column=0, sticky=tk.W, padx=5)
        ttk.Entry(top, textvariable=self.trim_coeff, width=10).grid(row=0, column=1, sticky=tk.W, padx=5)

        info_frame = ttk.LabelFrame(self.tab5, text="Информация")
        info_frame.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(info_frame, text="Точки среза (синхронизированы с Этапом 4):").pack(
            anchor=tk.W, padx=5, pady=2)
        self.txt_points = tk.Text(info_frame, height=8, width=80)
        self.txt_points.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(info_frame, text="Обновить из Этапа 4",
                   command=self._stage5_refresh_points).pack(pady=2)

        btn_frame = ttk.Frame(self.tab5)
        btn_frame.pack(fill=tk.X, padx=5, pady=10)
        tk.Button(btn_frame, text="СОХРАНИТЬ СРЕЗ ПО X",
                  command=self._stage5_save_x,
                  bg="#cce5ff", relief="raised",
                  font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=20, pady=5)
        tk.Button(btn_frame, text="СОХРАНИТЬ СРЕЗ ПО Y",
                  command=self._stage5_save_y,
                  bg="#cce5ff", relief="raised",
                  font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=20, pady=5)

        self.lbl_stage5_status = ttk.Label(self.tab5, text="Статус: ожидание.", foreground="blue")
        self.lbl_stage5_status.pack(pady=10)

        info = ttk.LabelFrame(self.tab5, text="Подсказка")
        info.pack(fill=tk.X, padx=5, pady=5)
        ttk.Label(info, wraplength=1100, justify=tk.LEFT,
                  text="Для каждой точки среза (Xi, Yi) вычисляются статистики по всем "
                       "адаптированным кривым: при фиксированном Xi — значения Y всех кривых "
                       "(и их min/trim/mean/max); при фиксированном Yi — значения X. "
                       "Используется коэффициент отсева. Результат — CSV-файл.").pack(
            padx=5, pady=5, anchor=tk.W)

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _on_tab_changed(self, event):
        try:
            current_tab = self.notebook.index(self.notebook.select())
            if current_tab == 4:
                self._stage5_refresh_points()
        except Exception:
            pass

    def _stage5_refresh_points(self):
        self.txt_points.delete(1.0, tk.END)
        if not self.slice_points:
            self.txt_points.insert(tk.END, "(список точек пуст — добавьте точки на Этапе 4)")
            return
        for i, (x, y) in enumerate(self.slice_points):
            self.txt_points.insert(tk.END, f"#{i + 1}: X={x:.10g}, Y={y:.10g}\n")

    def _stage5_save_x(self):
        if not self.slice_points:
            messagebox.showwarning("Внимание", "Список точек среза пуст.")
            return
        if not self.stage3_adapted_curves:
            messagebox.showerror("Ошибка", "Не загружены адаптированные кривые. Выполните Этап 3/4.")
            return
        try:
            k = float(self.trim_coeff.get().strip())
            if not (0.0 <= k <= 1.0):
                raise ValueError
        except ValueError:
            messagebox.showerror("Ошибка", "Коэффициент отсева должен быть числом от 0 до 1.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            title="Сохранить срез по X",
            initialfile="X_slice.csv",
            initialdir=BASE_DIR)
        if not path:
            return
        keys = sorted(self.stage3_adapted_curves.keys())
        N = len(keys)
        rows = []
        for x_given, _ in self.slice_points:
            y_values = []
            for d in keys:
                vs, pc = self.stage3_adapted_curves[d]
                y_val = float(np.interp(x_given, vs, pc, left=pc[0], right=pc[-1]))
                y_values.append(y_val)
            v_min, v_min_trim, v_mean_trim, v_max_trim, v_max = compute_trim_stats(y_values, k)
            row = [x_given, v_min, v_min_trim, v_mean_trim, v_max_trim, v_max] + y_values
            rows.append(row)
        col_names = ["X_given", "y_min", "y_min_trim", "y_mean_trim", "y_max_trim", "y_max"]
        col_names += [f"y_{i + 1}" for i in range(N)]
        try:
            write_csv(path, col_names, rows)
            self.lbl_stage5_status.config(text=f"Срез по X сохранён: {path}", foreground="green")
            self.status.set(f"Срез по X сохранён: {path}")
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))

    def _stage5_save_y(self):
        if not self.slice_points:
            messagebox.showwarning("Внимание", "Список точек среза пуст.")
            return
        if not self.stage3_adapted_curves:
            messagebox.showerror("Ошибка", "Не загружены адаптированные кривые. Выполните Этап 3/4.")
            return
        try:
            k = float(self.trim_coeff.get().strip())
            if not (0.0 <= k <= 1.0):
                raise ValueError
        except ValueError:
            messagebox.showerror("Ошибка", "Коэффициент отсева должен быть числом от 0 до 1.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            title="Сохранить срез по Y",
            initialfile="Y_slice.csv",
            initialdir=BASE_DIR)
        if not path:
            return
        keys = sorted(self.stage3_adapted_curves.keys())
        N = len(keys)
        rows = []
        for _, y_given in self.slice_points:
            x_values = []
            for d in keys:
                vs, pc = self.stage3_adapted_curves[d]
                x_val = float(np.interp(y_given, pc[::-1], vs[::-1], left=vs[-1], right=vs[0]))
                x_values.append(x_val)
            v_min, v_min_trim, v_mean_trim, v_max_trim, v_max = compute_trim_stats(x_values, k)
            row = [y_given, v_min, v_min_trim, v_mean_trim, v_max_trim, v_max] + x_values
            rows.append(row)
        col_names = ["Y_given", "x_min", "x_min_trim", "x_mean_trim", "x_max_trim", "x_max"]
        col_names += [f"x_{i + 1}" for i in range(N)]
        try:
            write_csv(path, col_names, rows)
            self.lbl_stage5_status.config(text=f"Срез по Y сохранён: {path}", foreground="green")
            self.status.set(f"Срез по Y сохранён: {path}")
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))

    # =========================================================
    # Служебные методы
    # =========================================================
    def _sync_settings(self):
        self.settings.update({
            "work_dir": self.work_dir.get().strip(),
            "file_type": self.file_type.get(),
            "func_name": self.func_name.get(),
            "trim_coeff": self.trim_coeff.get().strip(),
            "step_x": self.step_x.get().strip(),
            "step_y": self.step_y.get().strip(),
            "log_x": self.log_x.get(),
            "log_y": self.log_y.get(),
            "grid_type": self.grid_type.get(),
            # ИСПРАВЛЕНИЕ: используем grid_size_var
            "grid_size": self.grid_size_var.get(),
            # НОВОЕ: состояние чекбоксов отображения графиков
            "stage2_show_plot": self.stage2_show_plot.get(),
            "stage4_show_plot": self.stage4_show_plot.get(),
        })
        save_settings(self.settings)

    def _on_close(self):
        self._sync_settings()
        self.destroy()


if __name__ == "__main__":
    try:
        app = App()
        app.mainloop()
    except KeyboardInterrupt:
        print("\nПрограмма завершена пользователем.")