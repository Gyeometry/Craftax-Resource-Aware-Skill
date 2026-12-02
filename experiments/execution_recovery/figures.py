from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

P=Path(__file__).resolve().parent

def main():
    check=pd.read_json(P/"state_replay_check.json",typ="series")
    cases=pd.read_csv(P/"branches.csv")
    ticks=pd.read_csv(P/"branch_ticks.csv")
    assert int(check["checked"])==int((cases.applied>0).sum())
    plt.rcParams["font.family"]="Malgun Gothic"
    plt.rcParams["axes.unicode_minus"]=False
    palette=["#dadada","#24313b","#86a656","#447baa","#909596","#437249","#91a588","#d1b383","#51565a",
             "#a37352","#45c8d4","#bf722f","#794947","#ac9f70","#292f35","#c76b42","#8fae4a"]
    for label,select in [("success",(cases.applied>0)&(cases.b_goal>cases.a_goal)&((cases.b_pick+cases.b_sword)>0)),("failure",(cases.applied>0)&((cases.b_pick+cases.b_sword)==0))]:
        view=cases[select].sort_values(["seed","world"])
        if view.empty:
            continue
        ex=view.iloc[0]
        sub=ticks[(ticks.seed==ex.seed)&(ticks.world==ex.world)]
        pre=sub[(sub["mode"]=="B")&(sub.tick==ex.tick)].iloc[0]
        fig,ax=plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
        board=np.fromstring(pre.grid,sep=" ").reshape(7,9)
        ax[0].imshow(board,cmap=ListedColormap(palette),vmin=0,vmax=16)
        for y,x in np.argwhere(np.isin(board,[11,12])):
            ax[0].text(x,y,"작업대" if board[y,x]==11 else "화로",ha="center",va="center",color="white",fontsize=8)
        ax[0].scatter(4,3,c="white",edgecolors="black",marker="o")
        ax[0].set_title(f"복구 판단 직전, t={int(ex.tick)}")
        ax[0].set_xticks([])
        ax[0].set_yticks([])
        after=sub[sub.tick>=ex.tick]
        x_span=(after.x.min()-pre.x-.6,after.x.max()-pre.x+.6)
        y_span=(after.y.max()-pre.y+.6,after.y.min()-pre.y-.6)
        for a,m,goal in [(ax[1],"A",ex.a_goal),(ax[2],"B",ex.b_goal)]:
            d=sub[(sub["mode"]==m)&(sub.tick>=ex.tick)]
            a.plot(d.x-pre.x,d.y-pre.y,color="#38688c",marker=".",alpha=.75)
            u=d[d.recovery>0]
            a.scatter(u.x-pre.x,u.y-pre.y,s=35,color="#b24b1d",label="설비 복구")
            a.scatter(0,0,facecolors="none",edgecolors="black",s=90,label="분기 시작")
            labels=d[d.action.isin([8,9])].groupby(["x","y","action"])
            for (x,y,action),g in labels:
                stamp=str(int(g.tick.iloc[0]))
                if len(g)>1:
                    stamp+=f"~{int(g.tick.iloc[-1])} ({len(g)}회)"
                left=(x-pre.x)>(x_span[0]+x_span[1])/2
                a.annotate(f"{stamp}: {int(action)}",(x-pre.x,y-pre.y),textcoords="offset points",
                           xytext=(-5 if left else 5,8 if action==8 else -13),ha="right" if left else "left",fontsize=8)
            a.set_title(f"{m} · 공동 사용 {'달성' if goal else '미달성'}")
            a.set_xlabel("가로 상대 위치")
            a.set_ylabel("세로 상대 위치")
            a.set_xlim(*x_span)
            a.set_ylim(*y_span)
            a.set_aspect("equal",adjustable="box")
            a.legend(loc="best",fontsize=8)
        outcome="복구 후 철 도구 획득" if label=="success" else "복구 후에도 철 도구 미획득"
        fig.suptitle(f"{outcome} · 월드 {int(ex.world)} · 8: 작업대, 9: 화로")
        fig.savefig(P/f"paired_{label}.png",dpi=180)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,2.8),layout="constrained")
    ax.axis("off")
    labels=["AUTO 자원 조건","학습 Skill","반복 실패 감지","공개 격자 경로 탐색","Frozen PPO 복귀"]
    xs=np.linspace(.1,.9,len(labels))
    for x,label in zip(xs,labels):
        ax.text(x,.6,label,ha="center",va="center",bbox=dict(boxstyle="round,pad=.6",fc="#edf3f6",ec="#38688c"))
    for x,y in zip(xs[:-1],xs[1:]):
        ax.annotate("",xy=(y-.075,.6),xytext=(x+.074,.6),arrowprops=dict(arrowstyle="->"))
    ax.text(.5,.24,"복구는 학습 Skill의 행동을 대체하며 같은 16행동 예산을 사용한다.\n경로가 없으면 Skill의 제안을 실행한다. 기존 종료 조건에서 PPO로 돌아간다.",ha="center",va="center")
    fig.savefig(P/"control_flow.png",dpi=180)
    plt.close(fig)

if __name__=="__main__":
    main()
