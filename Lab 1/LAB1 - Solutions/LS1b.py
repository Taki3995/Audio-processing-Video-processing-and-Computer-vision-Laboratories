#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct  8 12:41:27 2020

@author: fdiaz
"""
from skimage.exposure import equalize_hist, histogram, rescale_intensity
from skimage.io import imread
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import rgb2hsv, hsv2rgb

plt.close('all')

E1=False # HISTOGRAM EQUALIZATION: GRAY-SCALE IMAGES
E2=True  # HISTOGRAM EQUALIZATION: COLOR IMAGES


"""
----------- HISTOGRAM EQUALIZATION: GRAY-SCALE IMAGES -------------------------

"""
if E1:

    # Computing and visualizing the histogram
    x=imread('pout.tif')
    h, b = histogram(x)
    plt.subplot(121), plt.imshow(x,cmap='gray')
    plt.subplot(122), plt.plot(b,h), plt.axis([0, 255, 0, max(h)])
    
    # Hitogram equalization
    x_eq = equalize_hist(x)
    h_eq, b_eq = histogram(x_eq)
    plt.figure(2)
    plt.subplot(121), plt.imshow(x_eq,cmap='gray')
    plt.subplot(122), plt.plot(b_eq,h_eq), plt.axis([0, 1, 0, max(h_eq)])
    
    # Comparing original and equalized images
    plt.figure(3)
    plt.subplot(121), plt.imshow(x,cmap='gray')
    plt.subplot(122), plt.imshow(x_eq,cmap='gray')
    
    # Comparing cumlative histograms of the original and equalized images
    ch=np.cumsum(h)
    ch_eq=np.cumsum(h_eq)
    plt.figure(4)
    plt.plot(b/np.max(b),ch, b_eq,ch_eq)

"""
----------- HISTOGRAM EQUALIZATION: COLOR IMAGES ------------------------------
"""
if E2:
     
    x=imread('187_0070.jpg')
    N,M,D = x.shape
    plt.imshow(x)
    
    # Histogram equalization of each RGB component
    xr=x[:,:,0]
    xg=x[:,:,1]
    xb=x[:,:,2]
    xr_eq = equalize_hist(xr)
    xg_eq = equalize_hist(xg)
    xb_eq = equalize_hist(xb)
    
    x_eq=np.zeros((N,M,D))
    x_eq[:,:,0]=xr_eq
    x_eq[:,:,1]=xg_eq
    x_eq[:,:,2]=xb_eq
    
    plt.figure(2)
    plt.imshow(x_eq)
    
    # histogram equalization of the V component (HSV)
    x_hsv=rgb2hsv(x)
    xv=x_hsv[:,:,2]
    xv_eq = equalize_hist(xv)
    x_hsv_eq=np.copy(x_hsv)
    x_hsv_eq[:,:,2]=xv_eq 
    x_hsv_eq_rgb=hsv2rgb(x_hsv_eq)
    
    plt.figure(3)
    plt.imshow(x_hsv_eq_rgb)
    
    # Contrast Linear stetching
    xv_lin=rescale_intensity(xv,in_range=(np.min(xv)+0.15,np.max(xv)-0.15),out_range=(0,1))
    x_hsv_lin=np.copy(x_hsv)
    x_hsv_lin[:,:,2]=xv_lin
    x_hsv_lin_rgb=hsv2rgb(x_hsv_lin)
    
    plt.figure(4)
    plt.imshow(x_hsv_lin_rgb)
    