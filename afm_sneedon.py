import numpy as np

def snnedon(d,E,d0=0,n = 0.5,a = 17.5):
    return np.tan(np.radians(a))*E*2/np.pi/(1-n**2)*(d-d0)**2

def calc_snnedon(app_force, delta, nu = 0.5, alpha = 17.5):
    """
    Sneddonモデルを用いてヤング率を計算する。
    Parameters
    ----------
    app_force : numpy.ndarray
        フォースカーブの一方向データ。コンタクトポイントから頂点までのデータ。[N]
    delta : numpy.ndarray
        押し込み量データ。コンタクトポイントから頂点までのデータ。[m]
    nu : float
        ポアソン比
    alpha: float
        カンチレバー半角[°]
    Returns
    -------
    float
        ヤング率。[Pa]
    """

    A              = (np.pi * (1 - nu ** 2)) / (2 * np.tan(np.radians(alpha)))
    force_fit      = np.abs(app_force) ** (1 / 2) # 直線化
    p              = np.polyfit(delta, force_fit, 1)
    #coe = [1e-6, 0]
    E  = A * p[0] ** 2
    d0 = A * p[1] ** 2
    return E,d0
