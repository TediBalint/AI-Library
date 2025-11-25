using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Dataset
{
	public class FileDataset : Dataset
	{
		public FileDataset(string file_path) : base(from_file(file_path))
		{
		}
		private static (List<List<Value>>, List<Value>) from_file(string file_path, string sep=";", string x_sep=".", string x_y_sep="\n")
		{
			string fileStr = File.ReadAllText(file_path);
			string[] splitted = fileStr.Split(x_y_sep);
			string[] x_data = splitted[0].Split(sep);
			List<Value> _y = splitted[1].Split(sep).Select(x => new Value(double.Parse(x))).ToList();
			List<List<Value>> _x = new List<List<Value>>();
			foreach (string x in x_data) 
			{
				string[] feature_data = x.Split(x_sep);
				_x.Add(feature_data.Select(x => new Value(double.Parse(x))).ToList());
			}
			return (_x, _y);
		}
	}
}
