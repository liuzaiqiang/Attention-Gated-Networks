"""独立测试保存无损标签、原图及 EMCAD 同口径 overlay；不参与训练或模型选择。"""
from pathlib import Path
import numpy as np
from PIL import Image
from utils.synapse_data import CLASSES

def save_case(root,case,image,gt,pred,save_png=True,class_names=CLASSES):
    path=Path(root)/case
    path.mkdir(exist_ok=False)
    # H5 没有经过核验的医学空间元数据，保留原始网格，不伪造 NIfTI spacing。
    np.savez_compressed(path/"volume.npz",image=image,label=gt.astype(np.uint8),prediction=pred)
    if not save_png:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import CSS4_COLORS
    from segmentation_mask_overlay import overlay_masks
    names=["red","darkorange","yellow","forestgreen","blue","purple","magenta","cyan"]
    cmap={k:CSS4_COLORS[k] for k in sorted(CSS4_COLORS) if k in names[:len(class_names)]}
    for z,(im,g,p) in enumerate(zip(image,gt,pred)):
        stem=f"slice_{z:04d}"
        lo,hi=float(im.min()),float(im.max())
        gray=np.zeros(im.shape,np.uint8) if hi==lo else np.clip((im-lo)*255/(hi-lo),0,255).astype(np.uint8)
        Image.fromarray(gray).save(path/(stem+"_image.png"))
        Image.fromarray(g.astype(np.uint8)).save(path/(stem+"_gt.png"))
        Image.fromarray(p.astype(np.uint8)).save(path/(stem+"_prediction.png"))
        for mask,suffix in ((g,"gt_overlay"),(p,"prediction_overlay")):
            fig=None
            try:
                fig=overlay_masks(im,[mask==i for i in range(1,len(class_names)+1)],labels=list(class_names),colors=cmap.copy(),mask_alpha=0.5)
                fig.savefig(path/(stem+"_"+suffix+".png"),bbox_inches="tight",dpi=300)
            finally:
                # 每张图释放所有当前进程的 figure，包含 overlay 内部失败时已创建的图。
                if fig is not None:
                    plt.close(fig)
                plt.close("all")
        fp=(p!=0)&(p!=g)
        fn=(g!=0)&(p!=g)
        Image.fromarray(fp.astype(np.uint8)*255).save(path/(stem+"_fp.png"))
        Image.fromarray(fn.astype(np.uint8)*255).save(path/(stem+"_fn.png"))
        error=np.zeros(p.shape+(3,),np.uint8)
        error[fp]=(255,164,35)
        error[fn]=(224,51,64)
        error[fp&fn]=(180,80,220)
        Image.fromarray(error).save(path/(stem+"_error.png"))
