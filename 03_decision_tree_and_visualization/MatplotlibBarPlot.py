import matplotlib.pyplot as plt 

def main():
    Language = ["C","C++","Java","Python"]
    Students = [30,40,35,55]

    plt.bar(
        Language,               #values of x axis
        Students,               #values of y axis
        width=0.6,              #width of bar
        edgecolor = "black",    #bordercolour of bar
        linewidth = 1,          #width of bar border
        alpha = 0.8,            #transperency (0.0 to 1.0)
        label = "Students"      #legend text

    )
    plt.grid(True)

    plt.title("Marvellous bar Plot")
    plt.xlabel("Languages")
    plt.ylabel("Number of Students")

    plt.legend()
    plt.show()

if __name__=="__main__":
    main()