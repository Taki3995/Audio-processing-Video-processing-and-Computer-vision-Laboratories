#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar  4 12:44:10 2020

@author: fdiaz
"""

import matplotlib.pyplot as plt
from skimage.io import imread
from skimage import filters
from skimage.util import random_noise
import numpy as np


plt.close('all')

x=imread('dreamers.png')
#plt.imshow(x,cmap='gray')

E1=False # LOW-PASS FILTERS
E2=False # HIGH-PASS FILTERS
E3=True  # MEDIAN FILTER


"""
------------- LOW-PASS FILTERS ------------------------------------------------

"""
if E1:
    
    # Gaussian low-pass filtering
    xf1 = filters.gaussian(x, sigma=5,mode='reflect')
    plt.figure()
    plt.subplot(121), plt.imshow(x,cmap='gray'), plt.title('Original')
    plt.subplot(122), plt.imshow(xf1,cmap='gray'), plt.title('Low-pass filtered')
    
    # Filtering with diferent values for the standard deviation
    M, N = x.shape
    sigmas=np.array([0.1, 0.5, 1, 2, 5, 10])
    Xf=np.zeros((M,N,sigmas.size))
    i=0
    for s in sigmas:
        Xf[:,:,i] = filters.gaussian(x, s)
        i+=1
    
    # Noise contamination
    x_n=random_noise(x,mode='gaussian',var=0.001)
    plt.figure()
    plt.subplot(121), plt.imshow(x,cmap='gray'), plt.title('Original')
    plt.subplot(122), plt.imshow(x_n,cmap='gray'), plt.title('Contaminated')
    
    # Filtering the contaminated image
    sigmas=np.array([2, 2.5, 3, 3.5, 4, 4.5, 5, 6])
    Xf=np.zeros((M,N,sigmas.size))
    Xf_n=np.zeros((M,N,sigmas.size))
    i=0
    for s in sigmas:
        Xf[:,:,i] = filters.gaussian(x, s)
        Xf_n[:,:,i] = filters.gaussian(x_n, s)
        plt.figure()
        plt.subplot(121), plt.imshow(Xf[:,:,i], cmap='gray')
        plt.title(f"Original filtered $\sigma$={s:.1f}")
        plt.subplot(122), plt.imshow(Xf_n[:,:,i] , cmap='gray')
        plt.title(f"Contaminated filtered $\sigma$={s:.1f}")
        i+=1

"""
------------- HIGH-PASS FILTERS -----------------------------------------------

"""        
if E2:
    # Horizontal edges
    xf2 = filters.sobel_h(x)
    plt.figure()
    plt.subplot(121), plt.imshow(x,cmap='gray'), plt.title('Original')
    plt.subplot(122), plt.imshow(xf2,cmap='gray'), plt.title('H_Sobel output')
    
    xf2_abs=np.abs(xf2)
    plt.figure()
    plt.subplot(121), plt.imshow(xf2,cmap='gray'), plt.title('H_Sobel output')
    plt.subplot(122), plt.imshow(xf2_abs,cmap='gray'), plt.title('Abs(H_Sobel output)')
    
#    xf2_edges=img_as_int(xf2_abs>0.2)
    xf2_edges=xf2_abs>0.4
    plt.figure()
    plt.imshow(xf2_edges, cmap='gray'), plt.title('H_Edge image')
    
    # Vertical Edges
    xf3 = filters.sobel_v(x)
    plt.figure()
    plt.subplot(121), plt.imshow(x,cmap='gray'), plt.title('Original')
    plt.subplot(122), plt.imshow(xf3,cmap='gray'), plt.title('V_Sobel output')
    
    xf3_abs=np.abs(xf3)
    plt.figure()
    plt.subplot(121), plt.imshow(xf3,cmap='gray'), plt.title('V_Sobel output')
    plt.subplot(122), plt.imshow(xf3_abs,cmap='gray'), plt.title('Abs(V_Sobel output)')
    
#    xf3_edges=img_as_int(xf3_abs>0.2)
    xf3_edges=xf3_abs>0.4
    plt.figure()
    plt.imshow(xf3_edges, cmap='gray'), plt.title('V_Edge image')
    
    # Gradient magnitude
    xf4 = filters.sobel(x)
    plt.figure()
    plt.subplot(121), plt.imshow(x,cmap='gray'), plt.title('Original')
    plt.subplot(122), plt.imshow(xf4,cmap='gray'), plt.title('Gradient Magnitude')    
    
"""
------------- MEDIAN FILTER ---------------------------------------------------

"""
if E3:
    #Median filtering
    xfm1=filters.median(x,np.ones((3,3)))
    xfm2=filters.median(x,np.ones((11,11)))
    plt.figure()
    plt.subplot(121), plt.imshow(x,cmap='gray'), plt.title('Original')
    plt.subplot(122), plt.imshow(xfm1, cmap='gray'), plt.title('Median filter 3x3')
    plt.figure()
    plt.subplot(121), plt.imshow(x, cmap='gray'), plt.title('Original')
    plt.subplot(122), plt.imshow(xfm2, cmap='gray'), plt.title('Median filter 11x11')
    
    #Noise contamination
    x_n=random_noise(x,mode='s&p', amount=0.02, salt_vs_pepper=0.5)
    
    # Gaussian vs. Median filtering
    x_n_fm=filters.median(x_n, np.ones((3,3)))
    plt.figure()
    plt.subplot(121),plt.imshow(x_n, cmap='gray'), plt.title('Contaminated')
    plt.subplot(122),plt.imshow(x_n_fm, cmap='gray'), plt.title('Median filter 3x3')
    

    x_n_fg=filters.gaussian(x_n,sigma=6)
    plt.figure()
    plt.subplot(121),plt.imshow(x_n, cmap='gray'), plt.title('Contaminated')
    plt.subplot(122),plt.imshow(x_n_fg, cmap='gray'), plt.title('Gaussian filter')