"""Mit python solsens_zeitkompass.py starten. Die Bedienung erfolgt ausschliesslich mit Matplotlib."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.widgets import Slider, Button
from datetime import timedelta
from solsens_modell import tagesdaten

DUNKEL, TUERKIS, ORANGE = "#183948", "#246878", "#b35123"
PAPIER = "#fafaf7"
RICHTUNGEN = ["N", "NO", "O", "SO", "S", "SW", "W", "NW"]


def normale(azimut, neigung):
    a, b = np.broadcast_arrays(np.radians(azimut), np.radians(neigung))
    return np.sin(b)*np.sin(a), np.sin(b)*np.cos(a), np.cos(b)


def dez(wert, stellen=2):
    return f"{wert:.{stellen}f}".replace(".", ",")


def richtung(j, k):
    return f"{5*k}° Azimut · {5*j}° Neigung" if j else "horizontal · 0° Neigung"


def zeichne_ansicht(daten, bedienung=True):
    """Zwei Karten desselben Felds. Regler und Timer bleiben an der Figur gebunden."""
    zeiten, werte, summen, ref, refsum = daten
    ende = zeiten + timedelta(minutes=2.5)
    beginn = zeiten[0] - timedelta(minutes=2.5)
    anzahl = len(zeiten)
    # Ein horizontaler Stützpunkt genügt. Gleichstände werden in Rasterreihenfolge aufgelöst.
    summen_suche = summen.copy()
    summen_suche[:, 0, 1:] = -np.inf
    beste = np.array(np.unravel_index(summen_suche.reshape(anzahl,-1).argmax(axis=1),
                                      summen.shape[1:])).T
    zustand = dict(i=anzahl-1, j=7, k=32, kumuliert=True, spielt=False)
    fig = plt.figure(figsize=(12.2,8.0),facecolor=PAPIER)
    fig.text(.055,.94,"Wie viel Sonne erreicht diese Dachfläche?",fontsize=20,weight="bold",color=DUNKEL)
    ort = fig.text(.055,.90,"",fontsize=10,color=DUNKEL)
    fig.text(.055,.978,"SOLSENS   /   STANDORTMESSUNG",fontsize=9,weight="bold",color=TUERKIS)
    fig.text(.055,.824,"Orientierung im Kompass",fontsize=13,weight="bold",color=DUNKEL)
    fig.text(.055,.795,"Mitte = horizontal   ·   Rand = senkrecht",fontsize=9,color=DUNKEL)
    fig.text(.535,.824,"Dieselbe Verteilung in 3D",fontsize=13,weight="bold",color=DUNKEL)
    fig.text(.535,.795,"Position = Flächennormale   ·   Farbe = Einstrahlung",fontsize=9,color=DUNKEL)

    polar = fig.add_axes([.075,.445,.31,.314],projection="polar")
    polar.set_theta_zero_location("N")
    polar.set_theta_direction(-1)
    a_rand = np.arange(-2.5,360,5)
    b_rand = np.r_[0,np.arange(2.5,90,5),90]
    farbe = plt.get_cmap("viridis")
    skalen = {True: colors.Normalize(0,max(.25,np.ceil(summen.max()*4)/4)),
              False: colors.Normalize(0,max(100,np.ceil(werte.max()/100)*100))}
    bild = polar.pcolormesh(np.radians(a_rand),b_rand,summen[-1],cmap=farbe,norm=skalen[True])
    polar.set_thetagrids(np.arange(0,360,45),RICHTUNGEN)
    polar.set(ylim=(0,90),rlabel_position=28)
    polar.set_yticks([30,60,90],["30°","60°",""])
    polar.tick_params(axis="y",colors="white",labelsize=8)
    polar.tick_params(axis="x",labelsize=9,pad=0)
    polar.grid(color="white",lw=.6,alpha=.4)
    polar.spines["polar"].set_visible(False)
    dachpunkt, = polar.plot([],[],"D",ms=7,color=ORANGE,mec="white",mew=1.4)
    bestpunkt, = polar.plot([],[],"*",ms=14,color="white",mec=DUNKEL,mew=.9)

    kub = fig.add_axes([.53,.416,.38,.365],projection="3d",facecolor=PAPIER)
    aa,bb = np.meshgrid(a_rand,b_rand)
    xyz = normale(aa,bb)
    kub.set_proj_type("ortho")
    kub.view_init(elev=25,azim=-80)
    kub.set(xlim=(-1.12,1.12),ylim=(-1.12,1.12),zlim=(-.1,1.05))
    kub.set_box_aspect((2.24,2.24,1.15),zoom=1.33)
    kub.set_axis_off()
    flaeche = kub.plot_surface(*xyz,facecolors=farbe(skalen[True](summen[-1])),rstride=1,cstride=1,
                               linewidth=0,shade=False,antialiased=False)
    for a, name in zip([0,90,180,270],RICHTUNGEN[::2]):
        x,y,_ = normale(a,90)
        kub.text(1.18*x,1.18*y,-.07,name,color=DUNKEL,ha="center",size=8,
                 bbox=dict(facecolor=PAPIER,edgecolor="none",pad=.4,alpha=.85))
    cax = fig.add_axes([.16,.37,.68,.014])
    balken = fig.colorbar(ScalarMappable(norm=skalen[True],cmap=farbe),cax=cax,orientation="horizontal")
    balken.ax.tick_params(labelsize=8,pad=1)

    fig.text(.055,.273,"★  Beste kumulierte Rasterlage",fontsize=11,weight="bold",color=DUNKEL)
    besttext = fig.text(.055,.238,"",fontsize=12,color=DUNKEL)
    fig.text(.055,.184,"◆  Gewählte Dachfläche",fontsize=11,weight="bold",color=ORANGE)
    dachtext = fig.text(.055,.163,"",fontsize=10,color=DUNKEL,linespacing=1.45,va="top")
    # Fehlende Fenster unterbrechen die Zeitkurven.
    l_ax = fig.add_axes([.585,.15,.37,.15],facecolor=PAPIER)
    zeitnetz = zeiten.to_series().asfreq("5min").index
    position = zeitnetz.get_indexer(zeiten)
    def zeitkurve(serie):
        y = np.full(len(zeitnetz), np.nan)
        y[position] = serie
        return y
    dachkurve, = l_ax.plot(zeitnetz,zeitkurve(werte[:,7,32]),lw=1.7,color=ORANGE,label="Dach · Modell")
    l_ax.plot(zeitnetz,zeitkurve(ref),lw=1.3,ls="--",color=TUERKIS,label="Horizontal · Sensor")
    cursor = l_ax.axvline(ende[-1],color=DUNKEL,lw=1)
    l_ax.set(xlim=(beginn,ende[-1]),ylim=(min(0,ref.min()),skalen[False].vmax),ylabel="W/m²")
    l_ax.spines[["top","right"]].set_visible(False)
    l_ax.grid(axis="y",color="#d5dddd",lw=.6)
    l_ax.tick_params(labelsize=8)
    l_ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M",tz=zeiten.tz))
    l_ax.xaxis.set_major_locator(mdates.HourLocator(interval=2,tz=zeiten.tz))
    l_ax.legend(loc="lower left",bbox_to_anchor=(0,1.005),ncol=2,fontsize=8,frameon=False)
    zeittext = fig.text(.055,.079,"",fontsize=10,color=TUERKIS,weight="bold")

    def anzeigen(i):
        i = int(i)
        zustand["i"] = i
        j,k = zustand["j"],zustand["k"]
        bj,bk = beste[i]
        kum = zustand["kumuliert"]
        feld = summen[i] if kum else werte[i]
        norm = skalen[kum]
        bild.set_array(feld)
        bild.set_norm(norm)
        flaeche.set_facecolors(farbe(norm(feld)).reshape(-1,4))
        if balken.mappable.norm is not norm:
            balken.mappable.set_norm(norm)
        balken.set_label("Kumulierte solare Einstrahlung  [kWh/m²]" if kum else
                         "Bestrahlungsstärke im letzten 5-min-Fenster  [W/m²]",fontsize=9)
        bestpunkt.set_data([np.radians(bk*5)],[bj*5])
        dachpunkt.set_data([np.radians(k*5)],[j*5])
        ort.set_text(f"Altstätten SG   ·   {beginn:%d.%m.%Y}   ·   {beginn:%H:%M}–{ende[i]:%H:%M %Z}"
                     f"   ·   {i+1} gültige Fenster à 5 min")
        besttext.set_text(f"{dez(summen[i,bj,bk],3)} kWh/m²  ·  {richtung(bj,bk)}")
        e = summen[i,j,k]
        relativ = f" ({dez(100*(e/refsum[i]-1),1)} % Differenz)" if refsum[i]>0 else ""
        dachtext.set_text(f"{richtung(j,k)}  ·  {dez(e,3)} kWh/m²\n"
                          f"Horizontal {dez(refsum[i],3)} kWh/m²{relativ}")
        dachkurve.set_ydata(zeitkurve(werte[:,j,k]))
        cursor.set_xdata([ende[i],ende[i]])
        zeittext.set_text(f"Fensterende {ende[i]:%H:%M}    ·    {i+1}/{anzahl}")
        if bedienung:
            fig.canvas.draw_idle()

    fig.text(.055,.008,"Pilotmessung · Hybrid K = 2 · 5°-Raster · Nominale solare Einstrahlung auf der Fläche. Der elektrische PV-Ertrag ist separat zu bestimmen.", fontsize=7,color="#4b626a")
    anzeigen(anzahl-1)
    if not bedienung:
        return fig, zustand, anzeigen

    regler = Slider(fig.add_axes([.33,.042,.54,.027]),"Zeit",0,max(1,anzahl-1),
                    valinit=anzahl-1,valstep=1,color=TUERKIS)
    regler.valtext.set_visible(False)
    regler.set_active(anzahl>1)
    regler.on_changed(lambda x: anzeigen(min(int(x),anzahl-1)))
    startknopf = Button(fig.add_axes([.055,.032,.10,.044]),"Abspielen")
    modus = Button(fig.add_axes([.165,.032,.105,.044]),"5-min-Wert")
    timer = fig.canvas.new_timer(interval=350)
    def stopp():
        timer.stop()
        zustand["spielt"] = False
        startknopf.label.set_text("Abspielen")
        fig.canvas.draw_idle()
    def weiter():
        if zustand["i"] >= anzahl-1:
            stopp()
        else:
            regler.set_val(zustand["i"]+1)
    def spielen(event):
        if zustand["spielt"]:
            stopp()
        else:
            if zustand["i"] == anzahl-1:
                regler.set_val(0)
            zustand["spielt"] = True
            startknopf.label.set_text("Pause")
            timer.start()
            fig.canvas.draw_idle()
    def wechseln(event):
        zustand["kumuliert"] = not zustand["kumuliert"]
        modus.label.set_text("5-min-Wert" if zustand["kumuliert"] else "Kumuliert")
        anzeigen(zustand["i"])
    def dach_waehlen(event):
        if event.inaxes is polar and event.xdata is not None and event.ydata is not None:
            zustand["j"] = int(np.clip(np.rint(event.ydata/5),0,18))
            zustand["k"] = int(np.rint(np.degrees(event.xdata)/5))%72 if zustand["j"] else 0
            anzeigen(zustand["i"])
    timer.add_callback(weiter)
    startknopf.on_clicked(spielen)
    modus.on_clicked(wechseln)
    fig.canvas.mpl_connect("button_press_event",dach_waehlen)
    fig.canvas.mpl_connect("close_event",lambda event: timer.stop())
    fig.solsens_bedienung = regler,startknopf,modus,timer
    return fig, zustand, anzeigen


if __name__ == "__main__":
    zeichne_ansicht(tagesdaten())
    plt.show()
