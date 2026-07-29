import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class Detect:
    def __init__(self, image):
        self.image = image

    def siftDetector(self):
        sift = cv2.SIFT_create()
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.key_points, self.descriptors = sift.detectAndCompute(gray, None)
        return self.key_points, self.descriptors

    def locateForgery(self, eps=40, min_samples=2):
        if self.descriptors is None:
            return None, 0
        clusters = DBSCAN(eps=eps, min_samples=min_samples).fit(self.descriptors)
        size = np.unique(clusters.labels_).shape[0] - 1
        forgery = self.image.copy()
        if (size == 0) and (np.unique(clusters.labels_)[0] == -1):
            print('No Forgery Found!!')
            return None, 0
        if size == 0:
            size = 1
        cluster_list = [[] for _ in range(size)]
        for idx in range(len(self.key_points)):
            if clusters.labels_[idx] != -1:
                cluster_list[clusters.labels_[idx]].append((int(self.key_points[idx].pt[0]), int(self.key_points[idx].pt[1])))

        for points in cluster_list:
            if len(points) > 1:
                for idx1 in range(1, len(points)):
                    cv2.line(forgery, points[0], points[idx1], (255, 0, 0), 5)
        return forgery, size

class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Forgery Detection")
        self.geometry("1200x800")  # Adjusted height to accommodate graph

        # Removed iconbitmap functionality to prevent cross-system errors

        # Add protocol to handle window close event
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.upload_button = tk.Button(self, text="Upload Image", command=self.upload_image)
        self.upload_button.pack(pady=20)

        self.run_button = tk.Button(self, text="Run Forgery Detection", command=self.run_detection, state=tk.DISABLED)
        self.run_button.pack(pady=20)

        self.save_button = tk.Button(self, text="Save Forgery Image", command=self.save_image, state=tk.DISABLED)
        self.save_button.pack(pady=20)

        # Create two labels for Before and After image display
        self.before_label = tk.Label(self, text="Before", font=("Arial", 14))
        self.before_label.pack(side=tk.LEFT, padx=10)
        
        self.image_label_before = tk.Label(self)
        self.image_label_before.pack(side=tk.LEFT, padx=10)

        self.after_label = tk.Label(self, text="After", font=("Arial", 14))
        self.after_label.pack(side=tk.LEFT, padx=10)

        self.image_label_after = tk.Label(self)
        self.image_label_after.pack(side=tk.LEFT, padx=10)

        # Create a placeholder for the graph
        self.graph_frame = tk.Frame(self)
        self.graph_frame.pack(pady=20)

        self.image_path = None
        self.detected_forgery = None

    def upload_image(self):
        self.image_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if not self.image_path:
            return
        self.image = cv2.imread(self.image_path)
        if self.image is None:
            messagebox.showerror("Error", "Failed to load image.")
            return
        
        # Resize the image to 12cm x 12cm (assuming 96 DPI)
        self.image = self.resize_image(self.image, 12, 12)
        
        self.display_image(self.image, self.image_label_before)
        self.run_button.config(state=tk.NORMAL)

    def run_detection(self):
        if self.image_path:
            detect = Detect(self.image)
            key_points, descriptors = detect.siftDetector()
            self.detected_forgery, num_clusters = detect.locateForgery()
            if self.detected_forgery is None:
                messagebox.showinfo("Result", "No forgery detected.")
            else:
                self.detected_forgery = self.resize_image(self.detected_forgery, 12, 12)
                self.display_image(self.detected_forgery, self.image_label_after)
                self.save_button.config(state=tk.NORMAL)
                messagebox.showinfo("Result", f"Forgery detected with {num_clusters} cluster(s).")
                self.display_graph(detect.key_points, num_clusters)

    def save_image(self):
        if self.detected_forgery is None:
            messagebox.showerror("Error", "No forgery image to save.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".png",
                                               filetypes=[("PNG files", "*.png"), ("All files", "*.*")])
        if file_path:
            cv2.imwrite(file_path, self.detected_forgery)
            messagebox.showinfo("Success", f"Image saved as {file_path}")

    def display_image(self, image, label):
        # Ensure the image is resized correctly
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        image = ImageTk.PhotoImage(image)
        label.config(image=image)
        label.image = image

    def display_graph(self, key_points, num_clusters):
        fig, ax = plt.subplots()
        points = np.array([kp.pt for kp in key_points])

        ax.scatter(points[:, 0], points[:, 1], c='blue', label='Key Points')
        ax.set_title(f"Forgery Detection Process ({num_clusters} cluster(s))")
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.legend()

        # Clear previous graph (if any)
        for widget in self.graph_frame.winfo_children():
            widget.destroy()

        # Display the graph on the tkinter window
        canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        canvas.draw()
        canvas.get_tk_widget().pack()

    def resize_image(self, image, cm_width, cm_height):
        dpi = 96
        width = int(dpi * cm_width / 2.54)  # Convert cm to pixels
        height = int(dpi * cm_height / 2.54)
        return cv2.resize(image, (width, height))

    def on_close(self):
        # Add any cleanup code here
        print("Application is closing. Performing cleanup...")
        self.quit()  # This will close the application immediately

if __name__ == "__main__":
    app = Application()
    app.mainloop()
