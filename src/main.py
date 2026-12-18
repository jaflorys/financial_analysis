import sys

import numpy as np
import pandas as pd
import yfinance as yf

from PyQt5.QtCore import Qt, QDate, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QDateEdit,
    QPushButton,
    QMessageBox,
    QGroupBox,
    QSplitter,
)

from matplotlib.figure import Figure
from matplotlib.colors import TwoSlopeNorm
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
import matplotlib.dates as mdates


# ============================================================
# Configuration
# ============================================================

TICKERS = [
    "VFORX",
    "VTIBX",
    "VTSAX",
    "VBTLX",
    "VGTSX",
]

# Minimum number of overlapping daily returns required
# to calculate a correlation.
MIN_CORRELATION_OBSERVATIONS = 3


# ============================================================
# Return Calculations
# ============================================================

def calculate_daily_returns(adjusted_prices):
    """
    Calculate daily total-return-consistent returns from
    dividend- and split-adjusted closing prices.

    Returns are decimal fractions:
        0.01 = 1%

    Missing prices are not forward-filled.
    """

    prices = adjusted_prices.copy()

    # Invalid or nonpositive prices cannot be used.
    prices = prices.where(prices > 0)

    # Explicit division avoids deprecated fill behavior.
    daily_returns = prices.div(prices.shift(1)).sub(1.0)

    daily_returns = daily_returns.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return daily_returns


# ============================================================
# Background Download Thread
# ============================================================

class DownloadThread(QThread):

    data_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)

    def __init__(self, tickers, start_date, end_date):
        super().__init__()

        self.tickers = list(tickers)
        self.start_date = start_date
        self.end_date = end_date

    def run(self):
        try:
            # yfinance's end date is exclusive.
            end_exclusive = (
                pd.Timestamp(self.end_date)
                + pd.Timedelta(days=1)
            ).strftime("%Y-%m-%d")

            data = yf.download(
                tickers=self.tickers,
                start=self.start_date,
                end=end_exclusive,
                interval="1d",

                # IMPORTANT:
                # Adjust Close for dividends and splits.
                auto_adjust=True,

                progress=False,
                threads=True,
                group_by="column",
            )

            if data is None or data.empty:
                raise ValueError(
                    "No price data returned for this date range."
                )

            # With auto_adjust=True, Close contains
            # dividend- and split-adjusted prices.
            if isinstance(data.columns, pd.MultiIndex):

                if "Close" not in data.columns.get_level_values(0):
                    raise ValueError(
                        "Adjusted closing prices are unavailable."
                    )

                prices = data["Close"].copy()

            else:

                if "Close" not in data.columns:
                    raise ValueError(
                        "Adjusted closing prices are unavailable."
                    )

                prices = data[["Close"]].copy()

                prices.columns = [self.tickers[0]]

            if isinstance(prices, pd.Series):
                prices = prices.to_frame(
                    name=self.tickers[0]
                )

            # Preserve requested ticker order.
            prices = prices.reindex(
                columns=self.tickers
            )

            # Ensure numeric values.
            prices = prices.apply(
                pd.to_numeric,
                errors="coerce",
            )

            # Remove invalid prices.
            prices = prices.replace(
                [np.inf, -np.inf],
                np.nan,
            )

            prices = prices.where(prices > 0)

            # Sort chronologically.
            prices = prices.sort_index()

            # Remove dates where every ticker is missing.
            prices = prices.dropna(how="all")

            if prices.empty:
                raise ValueError(
                    "No valid adjusted closing prices available."
                )

            self.data_ready.emit(prices)

        except Exception as exc:
            self.error_occurred.emit(str(exc))


# ============================================================
# Matplotlib Canvas
# ============================================================

class PlotCanvas(FigureCanvas):

    def __init__(self, parent=None):

        self.figure = Figure(
            figsize=(6, 4),
            dpi=100,
        )

        self.axes = self.figure.add_subplot(111)

        super().__init__(self.figure)

        self.setParent(parent)


# ============================================================
# Main Window
# ============================================================

class MainWindow(QMainWindow):

    # ========================================================
    # Background Fund Name Retrieval
    # ========================================================

    class FundNameThread(QThread):

        name_ready = pyqtSignal(str, str)

        def __init__(self, tickers):
            super().__init__()
            self.tickers = list(tickers)

        def run(self):

            for ticker in self.tickers:

                name = ticker

                try:
                    info = yf.Ticker(ticker).get_info()

                    if isinstance(info, dict):
                        name = (
                            info.get("longName")
                            or info.get("shortName")
                            or ticker
                        )

                except Exception:
                    # Yahoo metadata may occasionally
                    # be unavailable. Fall back to ticker.
                    pass

                self.name_ready.emit(
                    ticker,
                    str(name)
                )

    # ========================================================
    # Constructor
    # ========================================================

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "Mutual Fund Total Return Viewer"
        )

        self.resize(1300, 850)

        self.tickers = TICKERS.copy()

        # Adjusted closing prices
        self.prices = pd.DataFrame()

        # Daily adjusted total returns
        self.daily_returns = pd.DataFrame()

        # Download state
        self.loading = False
        self.queued_dates = None
        self.active_request_superseded = False
        self.download_thread = None

        # Last successfully requested date range
        self.loaded_dates = None
        self.active_dates = None

        # ----------------------------------------------------
        # Fund Name Cache
        # ----------------------------------------------------

        self.fund_names = {
            ticker: ticker
            for ticker in self.tickers
        }

        self.name_thread = None

        # ----------------------------------------------------
        # Plot Hover State
        # ----------------------------------------------------

        self.plot_lines = {}

        self.hover_annotation = None

        self.current_hover_ticker = None

        # ----------------------------------------------------
        # Build Interface
        # ----------------------------------------------------

        self.create_interface()

        self.status_label.setText(
            "Select dates and click Refresh Prices."
        )

        # Retrieve fund names in the background.
        self.start_fund_name_download()

    # ========================================================
    # Automatic Fund Name Retrieval
    # ========================================================

    def start_fund_name_download(self):

        if self.name_thread is not None:
            return

        self.name_thread = self.FundNameThread(
            self.tickers
        )

        self.name_thread.name_ready.connect(
            self.handle_fund_name
        )

        self.name_thread.start()

    def handle_fund_name(self, ticker, name):

        self.fund_names[ticker] = name

        # Update an already visible tooltip.
        if (
            self.current_hover_ticker == ticker
            and self.hover_annotation is not None
            and self.hover_annotation.get_visible()
        ):

            self.hover_annotation.set_text(
                f"{name}\nTicker: {ticker}"
            )

            self.canvas.draw_idle()

    # ========================================================
    # Create Interface
    # ========================================================

    def create_interface(self):

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)

        # Main vertical splitter
        self.main_splitter = QSplitter(Qt.Vertical)

        # ----------------------------------------------------
        # Top: Full-Width Plot
        # ----------------------------------------------------

        upper_panel = self.create_plot_panel()

        self.main_splitter.addWidget(upper_panel)

        # ----------------------------------------------------
        # Bottom: Controls and Correlation Matrix
        # ----------------------------------------------------

        self.bottom_splitter = QSplitter(Qt.Horizontal)

        lower_left = self.create_control_panel()
        lower_right = self.create_correlation_panel()

        self.bottom_splitter.addWidget(lower_left)
        self.bottom_splitter.addWidget(lower_right)

        self.main_splitter.addWidget(
            self.bottom_splitter
        )

        # ----------------------------------------------------
        # Initial Layout Proportions
        # ----------------------------------------------------

        self.main_splitter.setChildrenCollapsible(False)
        self.bottom_splitter.setChildrenCollapsible(False)

        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 1)

        main_layout.addWidget(self.main_splitter)

        self.main_splitter.setSizes([425, 425])
        self.bottom_splitter.setSizes([450, 850])

    # ========================================================
    # Top: Adjusted Price Plot
    # ========================================================

    def create_plot_panel(self):

        panel = QGroupBox(
            "Mutual Fund Adjusted Prices"
        )

        layout = QVBoxLayout(panel)

        self.canvas = PlotCanvas(self)

        self.toolbar = NavigationToolbar(
            self.canvas,
            self
        )

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        # ----------------------------------------------------
        # Percent Change Checkbox
        # ----------------------------------------------------

        self.percent_change_checkbox = QCheckBox(
            "Percent Change (Cumulative Total Return)"
        )

        self.percent_change_checkbox.setChecked(False)

        layout.addWidget(
            self.percent_change_checkbox
        )

        self.percent_change_checkbox.toggled.connect(
            self.update_plot
        )

        # ----------------------------------------------------
        # Mouse Hover Event
        # ----------------------------------------------------

        self.canvas.mpl_connect(
            "motion_notify_event",
            self.on_plot_hover
        )

        return panel

    # ========================================================
    # Bottom Left: Plot Controls
    # ========================================================

    def create_control_panel(self):

        panel = QGroupBox("Plot Controls")

        layout = QVBoxLayout(panel)

        layout.addWidget(
            QLabel("Select mutual funds:")
        )

        self.dataset_list = QListWidget()

        for index, ticker in enumerate(self.tickers):

            item = QListWidgetItem(ticker)

            item.setFlags(
                item.flags() | Qt.ItemIsUserCheckable
            )

            item.setCheckState(
                Qt.Checked
                if index == 0
                else Qt.Unchecked
            )

            self.dataset_list.addItem(item)

        layout.addWidget(self.dataset_list)

        # ----------------------------------------------------
        # Selection Buttons
        # ----------------------------------------------------

        button_layout = QHBoxLayout()

        check_all_button = QPushButton("Check All")
        uncheck_all_button = QPushButton("Uncheck All")

        button_layout.addWidget(check_all_button)
        button_layout.addWidget(uncheck_all_button)

        layout.addLayout(button_layout)

        check_all_button.clicked.connect(
            lambda: self.set_all_checked(True)
        )

        uncheck_all_button.clicked.connect(
            lambda: self.set_all_checked(False)
        )

        # ----------------------------------------------------
        # Date Controls
        # ----------------------------------------------------

        date_layout = QFormLayout()

        self.start_date = QDateEdit()
        self.end_date = QDateEdit()

        for date_edit in (
            self.start_date,
            self.end_date
        ):

            date_edit.setCalendarPopup(True)
            date_edit.setDisplayFormat("yyyy-MM-dd")

        today = QDate.currentDate()

        self.start_date.setDate(
            today.addYears(-1)
        )

        self.end_date.setDate(today)

        date_layout.addRow(
            "Start Date:",
            self.start_date
        )

        date_layout.addRow(
            "End Date:",
            self.end_date
        )

        layout.addLayout(date_layout)

        # ----------------------------------------------------
        # Refresh Button
        # ----------------------------------------------------

        self.refresh_button = QPushButton(
            "Refresh Prices"
        )

        layout.addWidget(self.refresh_button)

        # ----------------------------------------------------
        # Status Label
        # ----------------------------------------------------

        self.status_label = QLabel("Ready")

        self.status_label.setWordWrap(True)

        layout.addWidget(self.status_label)

        # ----------------------------------------------------
        # Connections
        # ----------------------------------------------------

        self.dataset_list.itemChanged.connect(
            self.update_plot
        )

        self.refresh_button.clicked.connect(
            self.download_prices
        )

        return panel

    # ========================================================
    # Bottom Right: Correlation Matrix
    # ========================================================

    def create_correlation_panel(self):

        panel = QGroupBox(
            "Investment Correlation Matrix"
        )

        layout = QVBoxLayout(panel)

        self.correlation_canvas = PlotCanvas(self)

        layout.addWidget(self.correlation_canvas)

        self.show_correlation_message(
            "Select at least two investments\n"
            "and refresh prices"
        )

        return panel

    # ========================================================
    # Get Selected Tickers
    # ========================================================

    def get_selected_tickers(self):

        return [
            self.dataset_list.item(i).text()
            for i in range(self.dataset_list.count())
            if self.dataset_list.item(i).checkState()
            == Qt.Checked
        ]

    # ========================================================
    # Refresh Prices
    # ========================================================

    def download_prices(self):

        start = self.start_date.date()
        end = self.end_date.date()

        if start > end:

            self.status_label.setText(
                "Invalid date range."
            )

            QMessageBox.warning(
                self,
                "Invalid Dates",
                "Start Date must be on or before End Date."
            )

            return

        start_string = start.toString("yyyy-MM-dd")
        end_string = end.toString("yyyy-MM-dd")

        if self.loading:

            self.queued_dates = (
                start_string,
                end_string
            )

            self.active_request_superseded = True

            self.status_label.setText(
                "Refresh queued..."
            )

            return

        self.start_price_download(
            start_string,
            end_string
        )

    # ========================================================
    # Start Background Price Download
    # ========================================================

    def start_price_download(
        self,
        start_string,
        end_string
    ):

        self.loading = True

        self.active_request_superseded = False

        self.active_dates = (
            start_string,
            end_string
        )

        self.status_label.setText(
            "Downloading adjusted prices..."
        )

        self.download_thread = DownloadThread(
            self.tickers,
            start_string,
            end_string
        )

        self.download_thread.data_ready.connect(
            self.handle_download
        )

        self.download_thread.error_occurred.connect(
            self.handle_error
        )

        self.download_thread.finished.connect(
            self.download_finished
        )

        self.download_thread.start()

    # ========================================================
    # Handle Downloaded Prices
    # ========================================================

    def handle_download(self, prices):

        if self.active_request_superseded:
            return

        self.prices = prices

        # Calculate adjusted daily total returns.
        self.daily_returns = calculate_daily_returns(
            self.prices
        )

        self.loaded_dates = self.active_dates

        available = [
            ticker
            for ticker in self.tickers
            if ticker in prices.columns
            and prices[ticker].notna().any()
        ]

        missing = [
            ticker
            for ticker in self.tickers
            if ticker not in available
        ]

        status = (
            f"Loaded {len(prices)} trading dates "
            f"for {len(available)} funds."
        )

        if missing:

            status += (
                " Missing data: "
                + ", ".join(missing)
            )

        self.status_label.setText(status)

        self.update_plot()

    # ========================================================
    # Handle Download Errors
    # ========================================================

    def handle_error(self, message):

        if self.active_request_superseded:
            return

        self.status_label.setText(
            f"Download failed: {message}"
        )

        QMessageBox.warning(
            self,
            "Download Error",
            message
        )

    # ========================================================
    # Download Finished
    # ========================================================

    def download_finished(self):

        self.loading = False

        self.download_thread = None

        if self.queued_dates is not None:

            start_string, end_string = self.queued_dates

            self.queued_dates = None

            self.start_price_download(
                start_string,
                end_string
            )

    # ========================================================
    # Update Price Plot
    # ========================================================

    def update_plot(self, *args):

        axes = self.canvas.axes
        axes.clear()

        # Reset hover state when redrawing.
        self.plot_lines = {}
        self.hover_annotation = None
        self.current_hover_ticker = None

        show_percent_change = (
            self.percent_change_checkbox.isChecked()
        )

        selected_tickers = self.get_selected_tickers()

        plotted_count = 0

        if not self.prices.empty:

            for ticker in selected_tickers:

                if ticker not in self.prices.columns:
                    continue

                series = self.prices[ticker].dropna()

                if series.empty:
                    continue

                if show_percent_change:

                    initial_price = series.iloc[0]

                    if initial_price <= 0:
                        continue

                    plot_values = (
                        series.div(initial_price).sub(1.0)
                        * 100.0
                    )

                else:

                    plot_values = series

                # --------------------------------------------
                # Create Plot Line
                # --------------------------------------------

                line, = axes.plot(
                    series.index,
                    plot_values,
                    label=ticker,
                    linewidth=1.5
                )

                # Make hovering easier.
                line.set_pickradius(7)

                # Associate line with ticker.
                self.plot_lines[line] = ticker

                plotted_count += 1

        # ----------------------------------------------------
        # Titles and Labels
        # ----------------------------------------------------

        axes.set_xlabel("Date")

        if show_percent_change:

            axes.set_title(
                "Cumulative Total Return"
            )

            axes.set_ylabel(
                "Total Return (%)"
            )

            axes.axhline(
                0,
                color="gray",
                linestyle="--",
                linewidth=0.8
            )

        else:

            axes.set_title(
                "Adjusted Closing Prices"
            )

            axes.set_ylabel(
                "Adjusted Price ($)"
            )

        axes.grid(True, alpha=0.3)

        # ----------------------------------------------------
        # Date Formatting
        # ----------------------------------------------------

        locator = mdates.AutoDateLocator()

        formatter = mdates.ConciseDateFormatter(
            locator
        )

        axes.xaxis.set_major_locator(locator)
        axes.xaxis.set_major_formatter(formatter)

        # ----------------------------------------------------
        # Legend
        # ----------------------------------------------------

        if plotted_count > 0:

            axes.legend(loc="best")

        elif self.prices.empty:

            axes.set_title(
                "No price data available"
            )

        else:

            axes.set_title(
                "No selected funds with valid data"
            )

        # ----------------------------------------------------
        # Create Hover Annotation
        # ----------------------------------------------------

        self.hover_annotation = axes.annotate(
            "",
            xy=(0, 0),
            xytext=(15, 15),
            textcoords="offset points",
            fontsize=10,
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor="lightyellow",
                edgecolor="gray",
                alpha=0.95
            ),
            zorder=100
        )

        self.hover_annotation.set_visible(False)

        # Keep tooltip from being clipped.
        self.hover_annotation.set_clip_on(False)

        self.canvas.figure.tight_layout()
        self.canvas.draw_idle()

        # Update correlation matrix.
        self.update_correlation_matrix()

    # ========================================================
    # Mouse Hover: Full Fund Name
    # ========================================================

    def on_plot_hover(self, event):

        annotation = self.hover_annotation

        if annotation is None:
            return

        # ----------------------------------------------------
        # Mouse Outside Plot
        # ----------------------------------------------------

        if (
            event.inaxes != self.canvas.axes
            or event.xdata is None
            or event.ydata is None
        ):

            self.hide_hover_annotation()
            return

        # ----------------------------------------------------
        # Identify Line Under Cursor
        # ----------------------------------------------------

        hovered_ticker = None

        for line, ticker in self.plot_lines.items():

            contains, details = line.contains(event)

            if contains:

                hovered_ticker = ticker
                break

        # ----------------------------------------------------
        # No Line Under Cursor
        # ----------------------------------------------------

        if hovered_ticker is None:

            self.hide_hover_annotation()
            return

        # ----------------------------------------------------
        # Retrieve Cached Fund Name
        # ----------------------------------------------------

        fund_name = self.fund_names.get(
            hovered_ticker,
            hovered_ticker
        )

        tooltip_text = (
            f"{fund_name}\n"
            f"Ticker: {hovered_ticker}"
        )

        # ----------------------------------------------------
        # Position Tooltip
        # ----------------------------------------------------

        annotation.xy = (
            event.xdata,
            event.ydata
        )

        annotation.set_text(tooltip_text)

        annotation.set_visible(True)

        self.current_hover_ticker = hovered_ticker

        self.canvas.draw_idle()

    # ========================================================
    # Hide Hover Annotation
    # ========================================================

    def hide_hover_annotation(self):

        if self.hover_annotation is None:
            return

        if self.hover_annotation.get_visible():

            self.hover_annotation.set_visible(False)

            self.current_hover_ticker = None

            self.canvas.draw_idle()

    # ========================================================
    # Display Correlation Message
    # ========================================================

    def show_correlation_message(self, message):

        axes = self.correlation_canvas.axes

        axes.clear()

        axes.set_xticks([])
        axes.set_yticks([])

        axes.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            transform=axes.transAxes,
            fontsize=11
        )

        self.correlation_canvas.draw_idle()

    # ========================================================
    # Update Correlation Matrix
    # ========================================================

    def update_correlation_matrix(self):

        if self.daily_returns.empty:

            self.show_correlation_message(
                "No daily return data available"
            )

            return

        selected_tickers = [
            ticker
            for ticker in self.get_selected_tickers()
            if ticker in self.daily_returns.columns
        ]

        if len(selected_tickers) < 2:

            self.show_correlation_message(
                "Select at least two investments"
            )

            return

        # ----------------------------------------------------
        # Adjusted Daily Total Returns
        # ----------------------------------------------------

        returns = self.daily_returns[
            selected_tickers
        ].copy()

        returns = returns.dropna(how="all")

        if len(returns) < MIN_CORRELATION_OBSERVATIONS:

            self.show_correlation_message(
                "Insufficient daily return data"
            )

            return

        # ----------------------------------------------------
        # Pearson Correlation Matrix
        # ----------------------------------------------------

        correlation_matrix = returns.corr(
            method="pearson",
            min_periods=MIN_CORRELATION_OBSERVATIONS
        )

        # ----------------------------------------------------
        # Prepare Heatmap
        # ----------------------------------------------------

        axes = self.correlation_canvas.axes
        axes.clear()

        matrix_values = np.ma.masked_invalid(
            correlation_matrix.to_numpy(dtype=float)
        )

        # Copy colormap so changing missing-value color
        # does not modify the shared colormap.
        from matplotlib import colormaps

        cmap = colormaps["RdBu"].copy()

        cmap.set_bad(color="#e5e5e5")

        norm = TwoSlopeNorm(
            vmin=-1,
            vcenter=0,
            vmax=1
        )

        axes.imshow(
            matrix_values,
            cmap=cmap,
            norm=norm,
            aspect="equal",
            interpolation="nearest"
        )

        # ----------------------------------------------------
        # Axis Labels
        # ----------------------------------------------------

        n = len(selected_tickers)

        axes.set_xticks(range(n))
        axes.set_yticks(range(n))

        axes.set_xticklabels(
            selected_tickers,
            rotation=45,
            ha="right"
        )

        axes.set_yticklabels(
            selected_tickers
        )

        axes.tick_params(
            axis="both",
            which="both",
            length=0
        )

        # ----------------------------------------------------
        # Correlation Values
        # ----------------------------------------------------

        for i in range(n):

            for j in range(n):

                value = correlation_matrix.iloc[i, j]

                if pd.isna(value):

                    label = "N/A"
                    text_color = "black"

                else:

                    label = f"{value:.2f}"

                    text_color = (
                        "white"
                        if abs(value) >= 0.65
                        else "black"
                    )

                axes.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                    fontweight="medium"
                )

        # ----------------------------------------------------
        # Cell Grid
        # ----------------------------------------------------

        axes.set_xticks(
            np.arange(-0.5, n, 1),
            minor=True
        )

        axes.set_yticks(
            np.arange(-0.5, n, 1),
            minor=True
        )

        axes.grid(
            which="minor",
            color="white",
            linewidth=1.5
        )

        axes.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

        axes.set_title(
            "Adjusted Daily Total Return Correlations",
            fontsize=11,
            pad=14
        )

        self.correlation_canvas.figure.tight_layout()
        self.correlation_canvas.draw_idle()

    # ========================================================
    # Check All / Uncheck All
    # ========================================================

    def set_all_checked(self, checked):

        self.dataset_list.blockSignals(True)

        state = (
            Qt.Checked
            if checked
            else Qt.Unchecked
        )

        for i in range(self.dataset_list.count()):

            self.dataset_list.item(i).setCheckState(
                state
            )

        self.dataset_list.blockSignals(False)

        self.update_plot()

    # ========================================================
    # Safe Application Shutdown
    # ========================================================

    def closeEvent(self, event):

        # Avoid destroying running QThread objects.
        # Allow background operations to finish before
        # the window is destroyed.

        active_threads = [
            thread
            for thread in (
                self.download_thread,
                self.name_thread
            )
            if thread is not None and thread.isRunning()
        ]

        if active_threads:

            self.status_label.setText(
                "Waiting for background downloads to finish..."
            )

            for thread in active_threads:
                thread.wait()

        event.accept()


# ============================================================
# Application Entry Point
# ============================================================

def main():

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()