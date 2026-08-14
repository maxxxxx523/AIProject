#include "Task.h"
#include <unordered_map>
#include <vector>
#include <iomanip>
#include <algorithm>
#include <iterator>
#include <functional>

class TaskManager
{
public:
	TaskManager() {
		nextID = 0;
		loadFromFile();  // 阶段四：启动时自动加载持久化数据
	}
	void showmenu();
	void addTask();
	int findTask(int id)const;
	bool deleteTask(int id);
	bool markTaskComplete(int id);
	void show_all_tasks();
	void listTasksByPriority();
	void listCompletedTasks();
	void listOverdueTasks();
	int getTaskCount() const;  // 返回已加载的任务数
	void set_discription(int id);

	// 阶段四：数据持久化
	bool saveToFile() const;
	bool loadFromFile();

private:
	std::unordered_map<int, Task> my_tasks;  // 哈希存储：ID → Task，O(1) 查找
	int nextID;

	void insertTask(const std::string& title_, const std::string& desc_, const std::string& dueDate_, int priority_);
	std::vector<Task> getAllTasksVector() const;  // 辅助：将哈希表值导出为 vector（用于排序/展示）
	void sortByDateTimeAscending();//-按创建日期排序
	void sortByDueDate(); //- 按截止日期排序
	void sortByPriority(); //- 按优先级排序
	std::vector<Task>getCompletedTasks()const;
	std::vector<Task>getOverdueTasks()const;
	void add_discription(int id,std::string new_discription);
};
