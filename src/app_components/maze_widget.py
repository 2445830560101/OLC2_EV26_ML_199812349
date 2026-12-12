import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def render_maze(transitable: 
                np.ndarray,
                pacman=None,
                ghosts=None,
                figsize=(6,5)
                ):
    H,W = transitable.shape
    fig, ax = plt.subplots(figsize=figsize)
    img = np.zeros((H,W,3))
    img[~transitable]=[0.23,0.35,0.55] #paredes
    img[transitable]=[0.05,0.08,0.15] #caminos
    ax.imshow(img)
    
    ax.set_xticks(np.arange(-0.5,W,1),minor=True)
    ax.set_yticks(np.arange(-0.5,H,1),minor=True)
    ax.grid(which='minor',color='gray',linewidth=0.3,alpha=0.3)
    ax.tick_params(which='minor',length=0)
    ax.set_xticks([])
    ax.set_yticks([])
    
    if pacman is not None and not(np.isnan(pacman[0]) or np.isnan(pacman[1])):
        ax.scatter([pacman[0]],[pacman[1]], s=300, c="yellow",
                    edgecolor="black",linewidth=1.5,zorder=5,label="Pac-Man")
    if ghosts:
        for i,(gx,gy,vuln) in enumerate(ghosts):
            if gx is None or gy is None:
                color="#cccccc" if vuln else ["#ff4444","#ff88cc","#66ccff","#ffaa33"][i%4]
                marker = "x" if vuln else "o"
                ax.scatter([gx],[gy],s=250,c=color,marker=marker,
                           edgecolors="black",linewidths=1.5,zorder=5,
                           label=f"F{i+1}{' (vuln)' if vuln else ''}"
                           )
    
    ax.legend(loc="upper right",fontsize=7,framealpha=0.8)
    fig.tight_layout()
    
    return fig,ax

def validate_positions(transitable: 
    np.ndarray,
    pacman,
    ghosts):
    H,W = transitable.shape
    errs=[]
    
    if pacman is None or pacman[0] is None or pacman[1] is None:
        errs.append("Falta Pac-Man")
    else:
        px,py = int(pacman[0]),int(pacman[1])
        if not (0<= px < W and 0 <= py < H):
            errs.append(f"Pac-Man fuera del mapa ({px},{py})")
        elif not transitable[px,py]:
            errs.append(f"Pac-Man en pared ({px},{py})")
        
    for i,(gx,gy,vuln) in enumerate(ghosts or []):
        if gx is None or gy is None:
            errs.append(f"Fantasmas {i+1} sin posicion")
            continue
        gx,gy = int(gx),int(gy)
        if not (0<=gx < W and 0 <=gy < H):
            errs.append(f"Fantasma {i+1} fuera del mapa")
        elif not transitable[gy,gx]:
            errs.append(f"Fantasmas {i+1} en pared ({gx},{gy})")
        elif pacman is not None and (px,py)== (gx,gy) and not vuln:
            errs.append(f"Pac-MAn colisiona con fantasma {i+1} no vulnerable")
    return (len(errs)==0,errs)

