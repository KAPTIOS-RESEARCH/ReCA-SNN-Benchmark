import matplotlib as mpl
import matplotlib.pyplot as plt

def set_plot_style():
    mpl.rcParams["figure.figsize"] = (6, 4)              # width, height in inches
    mpl.rcParams["figure.dpi"] = 900
    mpl.rcParams["figure.facecolor"] = 'white'# resolution

    # Fonts
    mpl.rcParams["font.size"] = 16 #
    mpl.rcParams["axes.titlesize"] = 18 #12 #
    mpl.rcParams["axes.labelsize"] = 16 #10 #
    mpl.rcParams["xtick.labelsize"] = 16 #8#
    mpl.rcParams["ytick.labelsize"] = 16 #8#
    mpl.rcParams["legend.fontsize"] = 12 #16 #9#

    # Line / marker defaults
    mpl.rcParams["lines.linewidth"] = 2 #3#2#1 #
    mpl.rcParams["lines.markersize"] = 6 #4#6

    # Axes style
    mpl.rcParams["axes.grid"] = False
    mpl.rcParams['axes.facecolor'] = 'white'
    mpl.rcParams["axes.linewidth"] = 1.0
    mpl.rcParams["axes.edgecolor"] = "grey" #### black
    mpl.rcParams["axes.spines.bottom"] = True ####
    mpl.rcParams["axes.spines.left"] = True ####
    mpl.rcParams["axes.spines.right"] = True
    mpl.rcParams["axes.spines.top"] = True
    mpl.rcParams['grid.alpha'] = 0.0
    mpl.rcParams['grid.linewidth'] = 0.8
    #mpl.rcParams['font.family'] = 'serif'

    # Save options
    mpl.rcParams["savefig.bbox"] = "tight"
    mpl.rcParams["savefig.dpi"] = 150

    #sns.set_style("whitegrid")
    # Optional: use a built-in general style as base
    plt.style.use("seaborn-v0_8-whitegrid")
