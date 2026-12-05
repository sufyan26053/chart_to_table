from io import BytesIO

import easyocr
import pandas as pd
import streamlit as st

from other_charts import extract_other_chart
from read_chart import extract_rows
from ring_comparison import add_share_change


@st.cache_resource
def load_reader():
    return easyocr.Reader(["en"], gpu=False)


def clear_results():
    st.session_state.pop("extracted_rows", None)
    st.session_state.pop("chart_editor", None)


st.title("Chart to Table")
st.write("Upload a chart and review the extracted values before exporting to Excel.")

chart_type = st.selectbox(
    "Chart type",
    ["Bar chart", "Pie chart", "Doughnut chart", "Line chart", "Scatter plot"],
    on_change=clear_results,
)
instructions = {
    "Bar chart": "Use a vertical or horizontal bar chart with visible category labels.",
    "Pie chart": "Use a flat pie chart with distinct slice colors. A color legend helps identify slices.",
    "Doughnut chart": "Use distinct segment colors. Charts with concentric rings and a shared legend can be compared.",
    "Line chart": "Use a line chart with colored lines, visible x-axis labels, and a linear y-axis.",
    "Scatter plot": "Use separate colored markers and readable numeric ticks on both linear axes.",
}
st.caption(instructions[chart_type] + " Values measured from the image are estimates.")

uploaded_file = st.file_uploader(
    "Choose a chart image",
    type=["png", "jpg", "jpeg"],
    on_change=clear_results,
)

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    chart_column, table_column = st.columns(2)

    with chart_column:
        st.image(image_bytes, caption="Uploaded chart")

    with table_column:
        if st.button("Extract data"):
            clear_results()
            with st.spinner("Reading the chart."):
                reader = load_reader()
                if chart_type == "Bar chart":
                    rows = extract_rows(reader, image_bytes)
                else:
                    rows = extract_other_chart(reader, image_bytes, chart_type)
                st.session_state["extracted_rows"] = rows

        rows = st.session_state.get("extracted_rows")

        if rows:
            edited_table = st.data_editor(
                pd.DataFrame(rows),
                hide_index=True,
                key="chart_editor",
            )

            export_table, periods = add_share_change(edited_table)
            if periods:
                first, last = periods
                with st.expander("Compare shares", expanded=True):
                    st.caption(f"Change from {first} to {last}, in percentage points.")
                    changes = export_table[["Category", "Change (pp)"]].dropna(subset=["Change (pp)"])
                    if not changes.empty:
                        gain = changes.loc[changes["Change (pp)"].idxmax()]
                        loss = changes.loc[changes["Change (pp)"].idxmin()]
                        if gain["Change (pp)"] > 0:
                            st.write(f"Largest gain · {gain['Category']} ({gain['Change (pp)']:+g} pp)")
                        if loss["Change (pp)"] < 0:
                            st.write(f"Largest decline · {loss['Category']} ({loss['Change (pp)']:+g} pp)")
                    st.dataframe(changes, hide_index=True)

            excel_file = BytesIO()
            export_table.to_excel(excel_file, index=False, engine="openpyxl")

            st.download_button(
                "Download Excel",
                data=excel_file.getvalue(),
                file_name="chart-data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        elif rows == []:
            st.warning("Could not extract values for the selected chart type. Check the type and try a clearer image.")
