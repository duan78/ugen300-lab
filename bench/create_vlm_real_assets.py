#!/usr/bin/env python3
"""
create_vlm_real_assets.py - Crée des images d'exemple pour le benchmark VLM sur images réelles.

Crée :
- Facture d'exemple (avec total, dates, etc.)
- Capture d'écran UI (boutons, texte)
- Photo simple (objet sur fond)

Usage:
    python bench/create_vlm_real_assets.py
"""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import os

# Créer le dossier
assets_dir = Path("bench/assets/vlm_real/images")
assets_dir.mkdir(parents=True, exist_ok=True)

# Créer une facture d'exemple
def create_invoice():
    img = Image.new('RGB', (800, 1000), 'white')
    draw = ImageDraw.Draw(img)
    
    # Entête
    draw.rectangle([(0, 0), (800, 100)], fill='#2c3e50')
    draw.text((50, 30), "FACTURE", fill='white', font=ImageFont.load_default())
    draw.text((50, 60), "N° 2024-001", fill='white', font=ImageFont.load_default())
    
    # Informations client
    draw.text((50, 150), "Client :", fill='black', font=ImageFont.load_default())
    draw.text((50, 180), "Jean Dupont", fill='black', font=ImageFont.load_default())
    draw.text((50, 210), "123 Rue de la Paix", fill='black', font=ImageFont.load_default())
    draw.text((50, 240), "75001 Paris", fill='black', font=ImageFont.load_default())
    
    # Date
    draw.text((50, 300), "Date : 20/12/2026", fill='black', font=ImageFont.load_default())
    
    # Tableau des articles
    draw.line([(50, 350), (750, 350)], fill='black', width=2)
    draw.text((50, 360), "Article", fill='black', font=ImageFont.load_default())
    draw.text((400, 360), "Qté", fill='black', font=ImageFont.load_default())
    draw.text((500, 360), "Prix unit.", fill='black', font=ImageFont.load_default())
    draw.text((650, 360), "Total", fill='black', font=ImageFont.load_default())
    
    draw.line([(50, 390), (750, 390)], fill='black', width=1)
    
    # Articles
    articles = [
        ("Service de conseil", "10", "150,00 €", "1 500,00 €"),
        ("Développement web", "40", "80,00 €", "3 200,00 €"),
        ("Maintenance", "5", "200,00 €", "1 000,00 €"),
    ]
    
    y = 410
    for article, qte, prix, total in articles:
        draw.text((50, y), article, fill='black', font=ImageFont.load_default())
        draw.text((400, y), qte, fill='black', font=ImageFont.load_default())
        draw.text((500, y), prix, fill='black', font=ImageFont.load_default())
        draw.text((650, y), total, fill='black', font=ImageFont.load_default())
        y += 30
    
    # Total
    draw.line([(50, 550), (750, 550)], fill='black', width=2)
    draw.text((500, 570), "TOTAL TTC :", fill='black', font=ImageFont.load_default())
    draw.text((650, 570), "5 700,00 €", fill='black', font=ImageFont.load_default())
    
    img.save(assets_dir / "invoice_2024_001.jpg", quality=95)
    print("Facture créée : invoice_2024_001.jpg")

# Créer une capture d'écran UI
def create_screenshot():
    img = Image.new('RGB', (1200, 800), '#f5f5f5')
    draw = ImageDraw.Draw(img)
    
    # Barre de titre
    draw.rectangle([(0, 0), (1200, 40)], fill='#333')
    draw.text((10, 10), "Mon Application Web", fill='white', font=ImageFont.load_default())
    
    # Menu
    draw.rectangle([(0, 40), (1200, 80)], fill='#444')
    for i, item in enumerate(["Accueil", "Produits", "Panier", "Compte"]):
        draw.text((50 + i * 200, 50), item, fill='white', font=ImageFont.load_default())
    
    # Contenu principal
    draw.rectangle([(50, 120), (400, 400)], fill='white', outline='#ddd')
    draw.text((70, 140), "Bienvenue !", fill='black', font=ImageFont.load_default())
    draw.text((70, 170), "Découvrez nos produits", fill='gray', font=ImageFont.load_default())
    
    # Bouton
    draw.rectangle([(70, 250), (200, 290)], fill='#4CAF50')
    draw.text((85, 260), "Acheter", fill='white', font=ImageFont.load_default())
    
    # Panneau latéral
    draw.rectangle([(800, 120), (1150, 500)], fill='white', outline='#ddd')
    draw.text((820, 140), "Panier", fill='black', font=ImageFont.load_default())
    draw.line([(820, 170), (1130, 170)], fill='#ddd', width=1)
    draw.text((820, 190), "Article 1 : 10,00 €", fill='black', font=ImageFont.load_default())
    draw.text((820, 220), "Article 2 : 20,00 €", fill='black', font=ImageFont.load_default())
    draw.line([(820, 260), (1130, 260)], fill='#ddd', width=1)
    draw.text((820, 280), "Total : 30,00 €", fill='black', font=ImageFont.load_default())
    
    # Bouton commander
    draw.rectangle([(820, 350), (1130, 400)], fill='#2196F3')
    draw.text((900, 365), "Commander", fill='white', font=ImageFont.load_default())
    
    img.save(assets_dir / "screenshot_webapp.jpg", quality=95)
    print("Capture d'écran créée : screenshot_webapp.jpg")

# Créer une photo simple
def create_photo():
    img = Image.new('RGB', (800, 600), '#87CEEB')  # Ciel bleu
    draw = ImageDraw.Draw(img)
    
    # Sol
    draw.rectangle([(0, 400), (800, 600)], fill='#90EE90')  # Herbe verte
    
    # Soleil
    draw.ellipse([(600, 50), (700, 150)], fill='#FFD700')
    
    # Maison simple
    draw.rectangle([(200, 250), (500, 450)], fill='#DEB887')  # Mur beige
    draw.polygon([(150, 250), (550, 250), (350, 150)], fill='#8B4513')  # Toit
    
    # Fenêtre
    draw.rectangle([(250, 300), (350, 380)], fill='#87CEEB')
    draw.rectangle([(380, 300), (480, 380)], fill='#87CEEB')
    
    # Porte
    draw.rectangle([(320, 380), (380, 450)], fill='#654321')
    draw.ellipse([(360, 410), (370, 420)], fill='#FFD700')  # Poignée
    
    img.save(assets_dir / "photo_house.jpg", quality=95)
    print("Photo créée : photo_house.jpg")

if __name__ == "__main__":
    print("Création des assets VLM real images...")
    create_invoice()
    create_screenshot()
    create_photo()
    print("\nTous les assets ont été créés avec succès !")
