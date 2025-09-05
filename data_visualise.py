# consolidated data
import pandas as pd

df = pd.read_excel(r"data\1.xlsx")


# visualise
import matplotlib.pyplot as plt

x1 = df["波数 (cm-1)"]
y = df["反射率 (%)"]
plt.scatter(x1, y)
plt.xlabel("1/λ")
plt.ylabel("α")
plt.title("1_raw")
plt.savefig(r"data\1_raw.png")
plt.show()

x2 = 1.0 / df["波数 (cm-1)"]
y = df["反射率 (%)"]
plt.scatter(x2, y)
plt.xlabel("λ")
plt.ylabel("α")
plt.title("1_upside")
plt.savefig(r"data\1_upside.png")
plt.show()


# consolidated data
import pandas as pd

df = pd.read_excel(r"data\2.xlsx")


# visualise
import matplotlib.pyplot as plt

x1 = df["波数 (cm-1)"]
y = df["反射率 (%)"]
plt.scatter(x1, y)
plt.xlabel("1/λ")
plt.ylabel("α")
plt.title("2_raw")
plt.savefig(r"data\2_raw.png")
plt.show()

x2 = 1.0 / df["波数 (cm-1)"]
y = df["反射率 (%)"]
plt.scatter(x2, y)
plt.xlabel("λ")
plt.ylabel("α")
plt.title("2_upside")
plt.savefig(r"data\2_upside.png")
plt.show()


# consolidated data
import pandas as pd

df = pd.read_excel(r"data\3.xlsx")


# visualise
import matplotlib.pyplot as plt

x1 = df["波数 (cm-1)"]
y = df["反射率 (%)"]
plt.scatter(x1, y)
plt.xlabel("1/λ")
plt.ylabel("α")
plt.title("3_raw")
plt.savefig(r"data\3_raw.png")
plt.show()

x2 = 1.0 / df["波数 (cm-1)"]
y = df["反射率 (%)"]
plt.scatter(x2, y)
plt.xlabel("λ")
plt.ylabel("α")
plt.title("3_upside")
plt.savefig(r"data\3_upside.png")
plt.show()


# consolidated data
import pandas as pd

df = pd.read_excel(r"data\4.xlsx")


# visualise
import matplotlib.pyplot as plt

x1 = df["波数 (cm-1)"]
y = df["反射率 (%)"]
plt.scatter(x1, y)
plt.xlabel("1/λ")
plt.ylabel("α")
plt.title("4_raw")
plt.savefig(r"data\4_raw.png")
plt.show()

x2 = 1.0 / df["波数 (cm-1)"]
y = df["反射率 (%)"]
plt.scatter(x2, y)
plt.xlabel("λ")
plt.ylabel("α")
plt.title("4_upside")
plt.savefig(r"data\4_upside.png")
plt.show()
