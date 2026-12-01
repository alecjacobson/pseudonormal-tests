// Diagnostic interface to libigl's exact predicates; no mesh repairs or tolerances.
#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <igl/box_simplices.h>
#include <igl/eytzinger_aabb.h>
#include <igl/triangle_triangle_adjacency.h>
#include <igl/predicates/point_mesh_closest_point.h>
#include <igl/predicates/exact_point_mesh_classify.h>
#include <igl/predicates/exact_point_triangle_closest_feature.h>
#include <igl/predicates/exact_point_triangle_squared_distance_compare.h>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
namespace nb=nanobind;
namespace predicates=igl::predicates;
using Matrix=Eigen::MatrixXd;
using Indices=Eigen::MatrixXi;
using Point=Eigen::RowVector3d;
using LongPoint=Eigen::Matrix<long double,1,3>;

struct Mesh
{
  Matrix vertices,lower,upper;
  Indices faces,neighbors,neighbor_edges;
  Eigen::VectorXi leaves;
  std::vector<std::vector<int>> incident;
  Mesh(const nb::DRef<const Matrix>& v,const nb::DRef<const Indices>& f):vertices(v),faces(f)
  {
    if(v.cols()!=3 || f.cols()!=3 || v.rows()==0 || f.rows()==0 || !v.allFinite() ||
       f.minCoeff()<0 || f.maxCoeff()>=v.rows()) throw std::invalid_argument("Invalid mesh arrays");
    Matrix minimum,maximum;
    igl::box_simplices(vertices,faces,minimum,maximum);
    igl::eytzinger_aabb(minimum,maximum,lower,upper,leaves);
    igl::triangle_triangle_adjacency(faces,neighbors,neighbor_edges);
    incident.resize(vertices.rows());
    for(int face=0;face<faces.rows();++face)
      for(int corner=0;corner<3;++corner) incident[faces(face,corner)].push_back(face);
  }
  std::vector<int> incidence(int face,int dimension,int local) const
  {
    if(dimension==2) return {face};
    std::vector<int> result=incident[faces(face,local)];
    if(dimension==1)
    {
      int other=faces(face,(local+1)%3);
      result.erase(std::remove_if(result.begin(),result.end(),[&](int f)
      {return (faces.row(f).array()==other).count()==0;}),result.end());
    }
    return result;
  }
  int feature(const Point& q,int face,int& local) const
  {
    const Point a=vertices.row(faces(face,0)),b=vertices.row(faces(face,1)),c=vertices.row(faces(face,2));
    return static_cast<int>(predicates::exact_point_triangle_closest_feature(q,a,b,c,local));
  }
  LongPoint normal(int face) const
  {
    const LongPoint a=vertices.row(faces(face,0)).cast<long double>();
    const LongPoint b=vertices.row(faces(face,1)).cast<long double>();
    const LongPoint c=vertices.row(faces(face,2)).cast<long double>();
    LongPoint n=(b-a).cross(c-a);
    if(n.norm()==0) return LongPoint::Zero();
    return n/n.norm();
  }
  long double weight(int face,int dimension,int local) const
  {
    const long double pi=std::acos(-1.0L);
    if(dimension==2) return 2*pi;
    if(dimension==1) return pi;
    const LongPoint a=vertices.row(faces(face,local)).cast<long double>();
    const LongPoint e=vertices.row(faces(face,(local+1)%3)).cast<long double>()-a;
    const LongPoint f=vertices.row(faces(face,(local+2)%3)).cast<long double>()-a;
    return std::atan2(e.cross(f).norm(),e.dot(f));
  }
  auto closest(const nb::DRef<const Matrix>& points) const
  {
    Indices labels(points.rows(),4); Matrix values(points.rows(),10);
    std::vector<std::vector<int>> sets;
    for(int i=0;i<points.rows();++i)
    {
      const Point q=points.row(i); Eigen::Index face; Point bary;
      const double distance=predicates::point_mesh_closest_point(q,vertices,faces,lower,upper,leaves,face,bary);
      int local,dimension=feature(q,face,local),location=9;
      try {location=-static_cast<int>(predicates::exact_point_mesh_classify(q,vertices,faces,face,neighbors,neighbor_edges));}
      catch(const std::invalid_argument&) {location=9;}
      const auto triangles=incidence(face,dimension,local);
      LongPoint n=LongPoint::Zero(),c=LongPoint::Zero();
      for(int j=0;j<3;++j) c+=static_cast<long double>(bary(j))*vertices.row(faces(face,j)).cast<long double>();
      for(int triangle:triangles)
      {
        int local_triangle=0;
        if(dimension==0)
          for(int j=0;j<3;++j) if(faces(triangle,j)==faces(face,local)) local_triangle=j;
        n+=weight(triangle,dimension,local_triangle)*normal(triangle);
      }
      labels.row(i)<<face,dimension,local,location;
      values(i,0)=distance;values.block<1,3>(i,1)=bary;
      values.block<1,3>(i,4)=c.cast<double>();values.block<1,3>(i,7)=n.cast<double>();
      sets.push_back(triangles);
    }
    return std::make_tuple(labels,values,sets);
  }
  auto inspect(const nb::DRef<const Matrix>& points,const nb::DRef<const Eigen::VectorXi>& query_ids,
    const nb::DRef<const Eigen::VectorXi>& triangles,const nb::DRef<const Eigen::VectorXi>& closest_faces) const
  {
    if(query_ids.size()!=triangles.size() || triangles.size()!=closest_faces.size())
      throw std::invalid_argument("Inconsistent triangle/query arrays");
    Indices labels(triangles.size(),3);Matrix values(triangles.size(),4);
    for(int i=0;i<triangles.size();++i)
    {
      const int face=triangles(i),best=closest_faces(i);const Point q=points.row(query_ids(i));
      int local,dimension=feature(q,face,local);
      const Point a=vertices.row(faces(face,0)),b=vertices.row(faces(face,1)),c=vertices.row(faces(face,2));
      const Point d=vertices.row(faces(best,0)),e=vertices.row(faces(best,1)),f=vertices.row(faces(best,2));
      const int compare=predicates::exact_point_triangle_squared_distance_compare(q,a,b,c,d,e,f);
      labels.row(i)<<dimension,local,compare;
      values(i,0)=weight(face,dimension,local);values.block<1,3>(i,1)=normal(face).cast<double>();
    }
    return std::make_tuple(labels,values);
  }
};
NB_MODULE(_taxonomy_exact,module)
{
  nb::class_<Mesh>(module,"Mesh")
    .def(nb::init<const nb::DRef<const Matrix>&,const nb::DRef<const Indices>&>())
    .def("closest",&Mesh::closest)
    .def("inspect",&Mesh::inspect);
}
