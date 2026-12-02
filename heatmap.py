import plotly.express as px

def draw(q, d, qt, dt):
    similarity = q @ d.T

    fig = px.imshow(
        similarity,
        x=dt,
        y=qt,
        color_continuous_scale=[
            [0.0, "#FFFFFF"],
            [0.25, "#E0F2FE"],
            [0.5, "#7DD3FC"],
            [0.75, "#38BDF8"],
            [1.0, "#0369A1"]
        ],
        aspect="auto",
        text_auto=".2f",
        labels={
            "x": "Hujjat tokenlari",
            "y": "So‘rov tokenlari",
            "color": "O‘xshashlik"
        },
        title="So‘rov va hujjat o‘xshashligi"
    )

    fig.update_layout(
        template="plotly_white",
        height=550,
        font=dict(size=12),
        title_x=0.5
    )

    fig.update_traces(
        xgap=1,
        ygap=1
    )

    fig.update_xaxes(tickangle=-45)

    return fig
